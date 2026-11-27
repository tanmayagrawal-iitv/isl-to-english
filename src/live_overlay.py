"""On-screen text for the live demo (OpenCV + numpy only): readable from across a room."""
import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _ascii(s): return s.encode("ascii", "ignore").decode()


def _wrap(text, scale, thick, max_w):
    lines, cur = [], ""
    for w in _ascii(text).split():
        t = (cur + " " + w).strip()
        if cv2.getTextSize(t, FONT, scale, thick)[0][0] <= max_w: cur = t
        else:
            if cur: lines.append(cur)
            cur = w
    if cur: lines.append(cur)
    return lines


def draw_overlay(img, status, color, fps, history, zoom=1.0):
    """img: BGR frame (already zoomed). history: list of dicts with 'raw' and 'polished'."""
    H, W = img.shape[:2]; s = zoom
    cv2.rectangle(img, (0, 0), (int(360 * s), int(44 * s)), (0, 0, 0), -1)
    cv2.putText(img, f"{status}   {fps:.0f} fps", (int(10 * s), int(31 * s)), FONT, 0.85 * s, color, max(1, int(2 * s)))
    items = []                                                    # (text, scale, colour, thickness), top to bottom
    for r in history[-3:-1]:
        for ln in _wrap(r["polished"] or r["raw"], 0.6 * s, max(1, int(s)), W - 30): items.append((ln, 0.6 * s, (170, 170, 170), max(1, int(s))))
    if history:
        r = history[-1]
        if r["polished"]:
            for ln in _wrap("raw: " + r["raw"], 0.6 * s, max(1, int(s)), W - 30): items.append((ln, 0.6 * s, (150, 200, 255), max(1, int(s))))
        for ln in _wrap(r["polished"] or r["raw"], 1.0 * s, max(1, int(2 * s)), W - 30): items.append((ln, 1.0 * s, (255, 255, 255), max(1, int(2 * s))))
    else:
        items.append(("Raise your hands to sign, lower them to finish.", 0.75 * s, (200, 200, 200), max(1, int(s))))
    heights = [int(cv2.getTextSize(t, FONT, sc, th)[0][1] * 1.7) for t, sc, _, th in items]
    top = H - sum(heights) - int(18 * s)
    shade = img.copy(); cv2.rectangle(shade, (0, top), (W, H), (0, 0, 0), -1)
    cv2.addWeighted(shade, 0.65, img, 0.35, 0, img)
    y = top + int(10 * s)
    for (t, sc, col, th), h in zip(items, heights):
        y += h; cv2.putText(img, t, (15, y - int(h * 0.25)), FONT, sc, col, th, cv2.LINE_AA)
    return img
