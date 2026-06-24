import cv2
import numpy as np
import pyautogui
import time
import keyboard
from collections import deque

# ─────────────────────────────────────────────────────────────────────────────
#  FIXES IN THIS VERSION (vs. wrist-tracking version)
#
#  1. PALM CENTER instead of wrist point.
#     The wrist (bottom-center of bbox) barely moves because it's the most
#     anatomically stable point relative to the forearm -- that's WHY your
#     cursor barely moved. Palm center (centroid of the lower 55% of the
#     contour, away from finger noise) moves naturally with real hand
#     translation but doesn't jump around when fingers open/close like a
#     full-contour centroid does.
#
#  2. REMOVED the raw pixel dead-zone.
#     It ran in camera space BEFORE the One Euro filter, so jitter was being
#     killed twice (once by a hard threshold, once by adaptive smoothing).
#     The combination ate real slow movements along with the jitter. The
#     One Euro filter already does this job correctly -- let it.
#
#  3. RETUNED One Euro filter.
#     min_cutoff raised so resting jitter is still smoothed, but small
#     deliberate movements aren't swallowed. Beta raised so fast movements
#     stay responsive instead of lagging.
#
#  4. FIST CLICK NO LONGER DRIFTS.
#     Old code: froze cursor at "last good position" the frame the fist was
#     CONFIRMED -- but confirmation takes 6 frames, and during those 6 frames
#     your hand is already mid-clench, changing the bounding box and dragging
#     the tracked point with it. By the time of confirmation, the "last good
#     position" was already corrupted by the clenching motion.
#     New code: keeps a rolling buffer of (position, frame_finger_count) and
#     when a fist IS confirmed, it reaches back into the buffer to the
#     position from BEFORE the finger count started dropping toward 0 --
#     i.e. your actual pointing position, not wherever your hand drifted to
#     while clenching.
# ─────────────────────────────────────────────────────────────────────────────

def nothing(x):
    pass


# ── ONE-EURO FILTER ───────────────────────────────────────────────────────────
class OneEuroFilter:
    def __init__(self, freq=30, min_cutoff=1.2, beta=0.15, d_cutoff=1.0):
        self.freq       = freq
        self.min_cutoff = min_cutoff
        self.beta       = beta
        self.d_cutoff   = d_cutoff
        self.x_prev     = None
        self.dx_prev    = 0.0
        self.t_prev     = None

    def _alpha(self, cutoff):
        tau = 1.0 / (2 * np.pi * cutoff)
        te  = 1.0 / self.freq
        return 1.0 / (1.0 + tau / te)

    def reset(self, x):
        self.x_prev  = x
        self.dx_prev = 0.0
        self.t_prev  = None

    def filter(self, x, t=None):
        if t is None:
            t = time.time()
        if self.x_prev is None or self.t_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x

        dt = t - self.t_prev
        if dt > 0:
            self.freq = 1.0 / dt
        self.t_prev = t

        a_d  = self._alpha(self.d_cutoff)
        dx   = (x - self.x_prev) * self.freq
        dx_f = a_d * dx + (1 - a_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_f)
        a      = self._alpha(cutoff)
        x_f    = a * x + (1 - a) * self.x_prev

        self.x_prev  = x_f
        self.dx_prev = dx_f
        return x_f

filter_x = OneEuroFilter(min_cutoff=0.5, beta=0.1)
filter_y = OneEuroFilter(min_cutoff=0.5, beta=0.1)


# ── PALM CENTER TRACKING POINT ───────────────────────────────────────────────
# Centroid of contour points in the LOWER portion of the hand (near the palm,
# away from fingertips). This moves with real hand translation but stays
# steady when fingers open/close/curl, unlike a full-contour centroid.
def get_palm_point(hand_contour):
    x, y, w, h = cv2.boundingRect(hand_contour)
    lower_cutoff = y + int(h * 0.45)   # bottom 55% of the bounding box = palm/wrist region
    pts = hand_contour.reshape(-1, 2)
    lower_pts = pts[pts[:, 1] >= lower_cutoff]

    if len(lower_pts) < 5:
        # fallback: bounding box center
        return x + w // 2, y + h // 2

    px = int(np.mean(lower_pts[:, 0]))
    py = int(np.mean(lower_pts[:, 1]))
    return px, py


# ── SCREEN-SPACE DEAD ZONE ────────────────────────────────────────────────────
# Applied AFTER mapping to screen coordinates and AFTER the speed multiplier --
# unlike the old version, this is sized in real on-screen pixels, so the
# trackbar value means what it says. This gates out pure mask/contour noise
# BEFORE it ever reaches the One Euro filter, instead of fighting the filter.
last_screen_x = None
last_screen_y = None

def apply_screen_dead_zone(mapped_x, mapped_y, dz):
    global last_screen_x, last_screen_y
    if last_screen_x is None:
        last_screen_x, last_screen_y = mapped_x, mapped_y
        return mapped_x, mapped_y
    dx = mapped_x - last_screen_x
    dy = mapped_y - last_screen_y
    dist = np.sqrt(dx*dx + dy*dy)
    if dist < dz:
        return last_screen_x, last_screen_y
    last_screen_x, last_screen_y = mapped_x, mapped_y
    return mapped_x, mapped_y

def last_screen_x_y_sync(mapped_x, mapped_y):
    # Keep the dead-zone tracker in sync when we bypass apply_screen_dead_zone
    # (e.g. while forcing the cursor to a screen edge). Without this, the
    # next normal frame would see a huge jump from the stale last_screen_x/y
    # and the dead zone would briefly swallow real movement.
    global last_screen_x, last_screen_y
    last_screen_x, last_screen_y = mapped_x, mapped_y



# ── MAPPING RANGE ─────────────────────────────────────────────────────────────
# The palm point never actually reaches y=0 even when your hand is at the very
# top of frame -- fingers are above the palm, so there's always a gap. If we
# map from [0, CAM_H] the cursor's real range is compressed and can never
# reach the screen edges. Instead this range is SEEDED from an explicit
# calibration step (you point at each screen edge once at startup) and maps
# THAT measured range to the full screen. It still expands further if you
# later reach beyond your calibrated extremes, but it no longer depends on
# passive adaptation alone, which was too slow/unreliable to ever capture
# the true top of your range during normal use.
class AdaptiveRange:
    def __init__(self, lo_guess, hi_guess, expand_margin=8):
        self.lo = lo_guess
        self.hi = hi_guess
        # A value has to exceed the current bound by MORE than this margin
        # to count as "you genuinely reached further." Without this, the
        # range silently re-widens by sub-pixel amounts every frame from
        # ordinary float noise in the smoothed signal -- and because map_to
        # divides by (hi - lo), that constant tiny range drift was directly
        # injecting jitter into the mapped output even with a perfectly
        # still hand. This margin makes the range a STABLE reference once
        # calibrated, only updating on real, deliberate over-reach.
        self.expand_margin = expand_margin

    def update(self, value):
        if value < self.lo - self.expand_margin:
            self.lo = value
        if value > self.hi + self.expand_margin:
            self.hi = value

    def map_to(self, value, out_lo, out_hi):
        if self.hi - self.lo < 1:
            return (out_lo + out_hi) / 2
        return np.interp(value, [self.lo, self.hi], [out_lo, out_hi])


# ── RAW PALM POINT SMOOTHING (camera space, BEFORE mapping) ──────────────────
# This is the critical missing piece. The One Euro filter runs AFTER mapping
# to screen coordinates and AFTER the speed multiplier -- by that point, a
# few pixels of raw camera-space mask/contour noise has already been
# amplified 2-3x by the calibrated range being narrower than the full frame,
# then amplified again by SPEED. A 3px wobble in the camera becomes 30-50px
# of screen shake before the filter ever sees it, so no amount of filter
# tuning downstream can fully tame it.
# Fix: average the raw palm point over a short rolling window IN CAMERA SPACE,
# before any mapping happens. This kills noise at its true scale (a few px)
# instead of fighting it after it's already been blown up.
PALM_SMOOTH_WINDOW = 7
palm_x_history = deque(maxlen=PALM_SMOOTH_WINDOW)
palm_y_history = deque(maxlen=PALM_SMOOTH_WINDOW)

def smooth_palm_point(px, py):
    palm_x_history.append(px)
    palm_y_history.append(py)
    return (sum(palm_x_history) / len(palm_x_history),
            sum(palm_y_history) / len(palm_y_history))


# ── SKIN MASK ─────────────────────────────────────────────────────────────────
def get_skin_mask(frame, bg_subtractor, cr_lo, cr_hi, cb_lo, cb_hi):
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)

    ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
    skin  = cv2.inRange(ycrcb,
                         np.array([0,   cr_lo, cb_lo]),
                         np.array([255, cr_hi, cb_hi]))

    fg    = bg_subtractor.apply(blurred, learningRate=0)
    _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)

    combined = cv2.bitwise_and(skin, fg)

    k        = np.ones((5, 5), np.uint8)
    combined = cv2.erode(combined,  k, iterations=1)
    combined = cv2.dilate(combined, k, iterations=4)

    return combined, skin


# ── LARGEST BLOB ONLY ─────────────────────────────────────────────────────────
def get_hand_contour(mask, min_area=3500):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, np.zeros_like(mask)
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area:
        return None, np.zeros_like(mask)

    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [largest], -1, 255, -1)
    return largest, clean



# ── FINGER COUNT ──────────────────────────────────────────────────────────────
def count_fingers(hand_contour, frame):
    x, y, w, h  = cv2.boundingRect(hand_contour)
    upper_cutoff = y + int(h * 0.65)
    upper_pts    = [pt[0] for pt in hand_contour if pt[0][1] < upper_cutoff]
    if len(upper_pts) < 5:
        return 0

    pts    = np.array(upper_pts)
    ys     = pts[:, 1].astype(float)
    tips   = []
    window = 18

    for i in range(window, len(ys) - window):
        local_min = np.min(ys[max(0, i-window): i+window])
        if ys[i] == local_min and ys[i] < (y + h * 0.80):
            if tips and abs(pts[i][0] - tips[-1][0]) < window:
                if ys[i] < tips[-1][1]:
                    tips[-1] = (pts[i][0], ys[i], pts[i])
                continue
            tips.append((pts[i][0], ys[i], pts[i]))
            cv2.circle(frame, tuple(pts[i]), 8, (0, 255, 255), -1)

    count = min(len(tips), 5)

    hull_area = cv2.contourArea(cv2.convexHull(hand_contour))
    if hull_area > 0:
        solidity = cv2.contourArea(hand_contour) / hull_area
        if solidity > 0.94 and count <= 1:
            count = 0

    return count


# ── INIT ──────────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
ret, test_frame = cap.read()
CAM_H, CAM_W    = test_frame.shape[:2]

# Fallback range in case calibration fails to capture good samples for a
# step (e.g. hand not detected) -- overwritten by real calibrated values
# once the calibration phase completes.
range_x = AdaptiveRange(CAM_W * 0.15, CAM_W * 0.85)
range_y = AdaptiveRange(CAM_H * 0.10, CAM_H * 0.80)

bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=300, varThreshold=40, detectShadows=False
)

cv2.namedWindow("Trackbars", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Trackbars", 500, 320)
cv2.createTrackbar("Cr Low",      "Trackbars", 133, 255, nothing)
cv2.createTrackbar("Cr High",     "Trackbars", 173, 255, nothing)
cv2.createTrackbar("Cb Low",      "Trackbars",  77, 255, nothing)
cv2.createTrackbar("Cb High",     "Trackbars", 127, 255, nothing)
cv2.createTrackbar("Speed-x10",   "Trackbars",  18,  40, nothing)
# Dead zone in SCREEN pixels (post-mapping). Cursor won't move at all until
# the mapped position shifts by more than this -- kills residual mask noise
# before it reaches the filter.
cv2.createTrackbar("Dead Zone",   "Trackbars",   6,  30, nothing)
# Smoothing: min_cutoff*10. Lower = smoother at rest, Higher = more responsive.
# Raw palm point is now pre-smoothed in camera space (see PALM_SMOOTH_WINDOW),
# so this filter no longer has to do all the work alone -- can run lighter.
cv2.createTrackbar("Smooth x10",  "Trackbars",   5,  30, nothing)
# Beta*100: how fast filter reacts to fast movement
cv2.createTrackbar("Beta x100",   "Trackbars",  10,  40, nothing)

WARMUP_FRAMES = 90
frame_count   = 0

# Finger stabilisation
stable_finger_count  = -1
pending_finger_count = None
pending_count_frames = 0
FINGER_CONFIRM_FRAMES        = 6   # frames needed to CONFIRM a new count (cautious -- avoids false positives)
FINGER_CONFIRM_FRAMES_RELEASE= 2   # frames needed to confirm LEAVING a fist (fast -- don't linger frozen)

# ── POSITION BUFFER FOR FIST-CLICK PRECISION ─────────────────────────────────
# Keeps the last N (screen_x, screen_y, finger_count) samples. When a fist is
# confirmed, we look back through the buffer to find the position from BEFORE
# the finger count started dropping -- i.e. where you were actually pointing,
# not wherever the tracker drifted to mid-clench.
POSITION_BUFFER_LEN = FINGER_CONFIRM_FRAMES + 6
position_buffer     = deque(maxlen=POSITION_BUFFER_LEN)

# Click state
last_click_time     = 0
CLICK_COOLDOWN       = 1.0
frozen_cursor_pos    = None
was_fist_last_frame  = False
clicking_enabled     = False
quit_flag            = False

def on_quit():
    global quit_flag
    quit_flag = True
    print("Exiting...")

def on_toggle():
    global clicking_enabled
    clicking_enabled = not clicking_enabled
    print("Clicking", "ON" if clicking_enabled else "OFF")

keyboard.add_hotkey("end", on_quit)
keyboard.add_hotkey("f8",  on_toggle)

screen_w, screen_h = pyautogui.size()
pyautogui.FAILSAFE  = False

sx, sy = screen_w // 2, screen_h // 2

print("=" * 60)
print("  Keep hand OUT OF FRAME for 3 seconds (warmup).")
print("  F8  = toggle clicking ON/OFF  (starts OFF)")
print("  END = quit from anywhere")
print("=" * 60)


def find_pre_fist_position(buffer):
    """
    Walk backwards through the position buffer to find the last position
    recorded while the hand still had a non-zero (or unknown -1) finger
    count BEFORE the run of fist (0) frames that led to confirmation.
    Falls back to the oldest buffered position if everything in the buffer
    is already a fist.
    """
    if not buffer:
        return None
    # Walk from newest to oldest, skip the trailing fist frames
    idx = len(buffer) - 1
    while idx >= 0 and buffer[idx][2] == 0:
        idx -= 1
    if idx >= 0:
        return (buffer[idx][0], buffer[idx][1])
    # Entire buffer was fist frames -- use the oldest sample we have
    return (buffer[0][0], buffer[0][1])


# ── CALIBRATION (palm range) ─────────────────────────────────────────────────
# Asks you to move your palm to the top, bottom, left, and right of your
# comfortable reach for a couple seconds each, and records the real palm-point
# extremes directly. This replaces blind guessing/slow adaptation -- it's why
# the cursor previously got stuck in the lower half: the mapping range never
# saw your true top-of-reach palm position.
CALIB_STEPS = [
    ("top",    "Move your OPEN HAND to the TOP of your comfortable reach"),
    ("bottom", "Move your OPEN HAND to the BOTTOM of your comfortable reach"),
    ("left",   "Move your OPEN HAND to the LEFT of your comfortable reach"),
    ("right",  "Move your OPEN HAND to the RIGHT of your comfortable reach"),
]
CALIB_HOLD_FRAMES = 45   # ~1.5s per step at 30fps, time to settle + sample
calib_step_idx     = 0
calib_frame_in_step = 0
calib_samples      = {"top": [], "bottom": [], "left": [], "right": []}
calibration_done   = False


# ── MAIN LOOP ─────────────────────────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame       = cv2.flip(frame, 1)
    frame_count += 1

    # ── WARMUP ───────────────────────────────────────────────────────────────
    if frame_count <= WARMUP_FRAMES:
        bg_subtractor.apply(frame, learningRate=0.02)
        left = WARMUP_FRAMES - frame_count
        pct  = int((frame_count / WARMUP_FRAMES) * (CAM_W - 40))
        cv2.rectangle(frame, (20, 65), (20 + pct, 85), (0, 200, 0), -1)
        cv2.rectangle(frame, (20, 65), (CAM_W - 20, 85), (255, 255, 255), 2)
        cv2.putText(frame, f"Calibrating background ({left} frames) — keep hand out",
                    (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
        cv2.imshow("Original Feed", frame)
        if cv2.waitKey(1) & 0xFF == ord('q') or quit_flag:
            break
        continue

    # ── CALIBRATION ─────────────────────────────────────────────────────────
    if not calibration_done:
        combined_mask, skin_mask = get_skin_mask(
            frame, bg_subtractor,
            cv2.getTrackbarPos("Cr Low",  "Trackbars"),
            cv2.getTrackbarPos("Cr High", "Trackbars"),
            cv2.getTrackbarPos("Cb Low",  "Trackbars"),
            cv2.getTrackbarPos("Cb High", "Trackbars"),
        )
        hand_contour, clean_mask = get_hand_contour(combined_mask)

        step_name, instruction = CALIB_STEPS[calib_step_idx]

        if hand_contour is not None:
            px, py = get_palm_point(hand_contour)
            cv2.circle(frame, (px, py), 10, (255, 0, 255), -1)
            # Only sample once the hand's been held roughly still for a
            # few frames into the step, so the very first transitional
            # frames (still moving toward position) don't get counted.
            if calib_frame_in_step > 10:
                calib_samples[step_name].append((px, py))

        calib_frame_in_step += 1

        pct = int((calib_frame_in_step / CALIB_HOLD_FRAMES) * (CAM_W - 40))
        cv2.rectangle(frame, (20, 65), (20 + min(pct, CAM_W-40), 85), (0, 200, 0), -1)
        cv2.rectangle(frame, (20, 65), (CAM_W - 20, 85), (255, 255, 255), 2)
        cv2.putText(frame, f"CALIBRATION {calib_step_idx+1}/{len(CALIB_STEPS)}: {instruction}",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
        cv2.putText(frame, "Hold steady...",
                    (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow("Original Feed", frame)

        if calib_frame_in_step >= CALIB_HOLD_FRAMES:
            calib_step_idx += 1
            calib_frame_in_step = 0
            if calib_step_idx >= len(CALIB_STEPS):
                # All steps done -- compute extremes from collected samples.
                tops    = calib_samples["top"]
                bottoms = calib_samples["bottom"]
                lefts   = calib_samples["left"]
                rights  = calib_samples["right"]

                if tops:
                    range_y.lo = min(p[1] for p in tops)
                if bottoms:
                    range_y.hi = max(p[1] for p in bottoms)
                if lefts:
                    range_x.lo = min(p[0] for p in lefts)
                if rights:
                    range_x.hi = max(p[0] for p in rights)

                # Safety: if calibration failed to capture a usable range
                # (e.g. hand wasn't detected during a step), keep the
                # fallback guess already set on range_x/range_y instead of
                # collapsing to a zero-width range.
                if range_y.hi - range_y.lo < 20:
                    range_y.lo, range_y.hi = CAM_H * 0.10, CAM_H * 0.80
                if range_x.hi - range_x.lo < 20:
                    range_x.lo, range_x.hi = CAM_W * 0.15, CAM_W * 0.85

                calibration_done = True
                print(f"Calibration complete. X range: {range_x.lo:.0f}-{range_x.hi:.0f}  "
                      f"Y range: {range_y.lo:.0f}-{range_y.hi:.0f}")

        if cv2.waitKey(1) & 0xFF == ord('q') or quit_flag:
            break
        continue

    # ── TRACKBARS ─────────────────────────────────────────────────────────────
    cr_lo    = cv2.getTrackbarPos("Cr Low",     "Trackbars")
    cr_hi    = cv2.getTrackbarPos("Cr High",    "Trackbars")
    cb_lo    = cv2.getTrackbarPos("Cb Low",     "Trackbars")
    cb_hi    = cv2.getTrackbarPos("Cb High",    "Trackbars")
    speed_r  = cv2.getTrackbarPos("Speed-x10",  "Trackbars")
    dz       = cv2.getTrackbarPos("Dead Zone",  "Trackbars")
    smooth_r = cv2.getTrackbarPos("Smooth x10", "Trackbars")
    beta_r   = cv2.getTrackbarPos("Beta x100",  "Trackbars")

    SPEED               = max(0.5, speed_r / 10.0)
    filter_x.min_cutoff = max(0.1, smooth_r / 10.0)
    filter_y.min_cutoff = max(0.1, smooth_r / 10.0)
    filter_x.beta       = max(0.001, beta_r / 100.0)
    filter_y.beta       = max(0.001, beta_r / 100.0)

    # ── MASK + CONTOUR ────────────────────────────────────────────────────────
    combined_mask, skin_mask = get_skin_mask(
        frame, bg_subtractor, cr_lo, cr_hi, cb_lo, cb_hi
    )
    hand_contour, clean_mask = get_hand_contour(combined_mask)

    raw_finger_count = stable_finger_count
    hand_found = hand_contour is not None

    if hand_found:
        cv2.drawContours(frame, [hand_contour], -1, (0, 255, 0), 2)

        # ── PALM TRACKING POINT ──────────────────────────────────────────────
        px_raw, py_raw = get_palm_point(hand_contour)
        # Smooth in CAMERA SPACE first, before mapping/speed amplify noise.
        px, py = smooth_palm_point(px_raw, py_raw)
        cv2.circle(frame, (int(px), int(py)), 8, (255, 0, 255), -1)   # magenta = smoothed palm point
        cv2.circle(frame, (px_raw, py_raw), 3, (0, 255, 255), -1)     # yellow = raw palm point (for comparison)

        # Map using the CALIBRATED range (seeded from the calibration step,
        # still expands if you reach further than calibrated) -- not the raw
        # [0, CAM_W]/[0, CAM_H], so your actual reach maps to the FULL screen.
        range_x.update(px)
        range_y.update(py)
        mapped_x = range_x.map_to(px, 0, screen_w)
        mapped_y = range_y.map_to(py, 0, screen_h)

        # Speed boost around screen centre (expands small hand movements)
        mapped_x = np.clip(screen_w/2 + (mapped_x - screen_w/2) * SPEED, 0, screen_w-1)
        mapped_y = np.clip(screen_h/2 + (mapped_y - screen_h/2) * SPEED, 0, screen_h-1)

        # Screen-space dead zone: gates out residual mask/contour noise
        # BEFORE it reaches the filter, instead of fighting the filter for it.
        mapped_x, mapped_y = apply_screen_dead_zone(mapped_x, mapped_y, dz)

        # One-euro filter smoothing
        t  = time.time()
        sx = filter_x.filter(mapped_x, t)
        sy = filter_y.filter(mapped_y, t)

        # ── FINGER COUNT ─────────────────────────────────────────────────────
        raw_finger_count = count_fingers(hand_contour, frame)

        x, y, w, h = cv2.boundingRect(hand_contour)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (100, 100, 255), 1)
        cv2.putText(frame, f"Raw:{raw_finger_count}",
                    (10, CAM_H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,0), 1)

    # Record this frame's position + finger count into the rolling buffer,
    # tagged with the RAW finger count (not yet stabilised) so we can see
    # exactly when the clench started.
    position_buffer.append((sx, sy, raw_finger_count))

    # ── FINGER STABILISATION ──────────────────────────────────────────────────
    # Asymmetric debounce: entering a fist (going TO 0) uses the cautious
    # full FINGER_CONFIRM_FRAMES to avoid false fist triggers from a flickery
    # raw count. LEAVING a fist (going FROM 0 to anything else) uses a much
    # shorter window -- there's no real risk in reacting quickly to "hand
    # opened," and the long freeze-after-open you were seeing was this
    # threshold being the same in both directions.
    if raw_finger_count != pending_finger_count:
        pending_finger_count = raw_finger_count
        pending_count_frames = 1
    else:
        pending_count_frames += 1

    leaving_fist = (stable_finger_count == 0 and pending_finger_count != 0)
    confirm_threshold = FINGER_CONFIRM_FRAMES_RELEASE if leaving_fist else FINGER_CONFIRM_FRAMES

    if pending_count_frames >= confirm_threshold:
        stable_finger_count = pending_finger_count

    # ── CURSOR MOVEMENT ───────────────────────────────────────────────────────
    is_fist = (stable_finger_count == 0)
    fist_just_formed = is_fist and not was_fist_last_frame   # capture BEFORE overwriting below

    if is_fist:
        # On the FIRST frame the fist is confirmed, look back through the
        # buffer to find where the hand was BEFORE it started clenching --
        # that's the real target, not wherever the tracker drifted to
        # while the hand shape was changing.
        if not was_fist_last_frame:
            frozen_cursor_pos = find_pre_fist_position(position_buffer)
            if frozen_cursor_pos:
                # Re-anchor the filters so they don't snap/lag when we
                # resume tracking after the fist opens again.
                filter_x.reset(frozen_cursor_pos[0])
                filter_y.reset(frozen_cursor_pos[1])

        if frozen_cursor_pos:
            pyautogui.moveTo(frozen_cursor_pos[0], frozen_cursor_pos[1], _pause=False)
            lx = int(np.interp(frozen_cursor_pos[0], [0, screen_w], [0, CAM_W]))
            ly = int(np.interp(frozen_cursor_pos[1], [0, screen_h], [0, CAM_H]))
            cv2.drawMarker(frame, (lx, ly), (0,0,255), cv2.MARKER_CROSS, 30, 3)
            cv2.circle(frame, (lx, ly), 18, (0,0,255), 2)
    else:
        frozen_cursor_pos = None
        if hand_found:
            pyautogui.moveTo(sx, sy, _pause=False)

    was_fist_last_frame = is_fist

    # ── CLICK ─────────────────────────────────────────────────────────────────
    # Edge-triggered: click fires ONCE on the frame the fist is newly
    # confirmed (is_fist just became True), not repeatedly every
    # CLICK_COOLDOWN seconds for as long as the fist is held. The old
    # level-triggered version kept clicking every second while you held a
    # fist -- including during the brief debounce window after you'd
    # already started opening your hand again, which looked like "keeps
    # clicking even when I open the fist."
    now = time.time()
    if fist_just_formed and clicking_enabled:
        if now - last_click_time > CLICK_COOLDOWN and frozen_cursor_pos:
            pyautogui.click(frozen_cursor_pos[0], frozen_cursor_pos[1])
            last_click_time = now
            print(f"--> Click at {frozen_cursor_pos[0]:.0f}, {frozen_cursor_pos[1]:.0f}")

    # ── HUD ───────────────────────────────────────────────────────────────────
    display = stable_finger_count if stable_finger_count != -1 else "?"
    state_map = {
        0: ("FIST — CLICK [FROZEN]", (0,   0, 255)),
        1: ("1 FINGER — TRACKING",   (0, 255, 255)),
        2: ("2 FINGERS",             (0, 200, 255)),
        3: ("3 FINGERS",             (0, 165, 255)),
        4: ("4 FINGERS",             (0, 130, 255)),
        5: ("OPEN PALM",             (0, 255,   0)),
    }

    cv2.putText(frame, f"Fingers: {display}",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 50, 50), 2)

    if stable_finger_count in state_map:
        txt, col = state_map[stable_finger_count]
        cv2.putText(frame, txt, (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)

    c_txt = "F8: Click ON " if clicking_enabled else "F8: Click OFF"
    c_col = (0, 255, 0)      if clicking_enabled else (0, 0, 255)
    cv2.putText(frame, c_txt, (CAM_W - 175, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, c_col, 2)
    cv2.putText(frame, "END: Quit", (CAM_W - 120, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

    cv2.putText(frame,
                f"Speed:{SPEED:.1f}x  DZ:{dz}px  Smooth:{smooth_r/10:.1f}  Beta:{beta_r/100:.2f}",
                (10, CAM_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150,150,150), 1)

    cv2.imshow("Original Feed", frame)
    cv2.imshow("Skin Mask",     skin_mask)
    cv2.imshow("Clean Mask",    clean_mask)

    if quit_flag or cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()