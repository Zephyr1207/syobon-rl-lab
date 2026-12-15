"""Goal progress and replay trajectory measurements."""

def pole_approach_metrics(player_x, player_bottom, flag_x, flag_width, flag_top, margin=12):
    """Distance until the whole player clears the far edge and has headroom.

    Coordinates are world x and screen y; smaller screen y is higher.
    Zero requires both conditions at the same frame, not just the leading edge.
    """
    gap = max(0.0, flag_x + flag_width + margin - player_x)
    clearance = player_bottom - flag_top  # Negative is above the flag top.
    height_shortfall = max(0.0, clearance + margin)
    return gap + height_shortfall, gap, clearance


def trajectory_samples(rows, interval=30):
    """Sample recorded positions by elapsed game frames (a heuristic, not visual proof)."""
    result = []
    frame = 0
    next_sample = interval
    for row in rows:
        frame += int(row['frames_executed'])
        while frame >= next_sample:
            result.append([float(row['x']), float(row['y'])])
            next_sample += interval
    return result


def distinct_trajectory(candidate, previous, threshold=40, required=5):
    """Require differences at five sampled times; replay is needed to judge visually."""
    for other in previous:
        count = sum(1 for (x,y), (ox,oy) in zip(candidate, other['trajectory'])
                    if (x-ox)**2 + (y-oy)**2 >= threshold**2)
        if count < required:
            return False
    return True
