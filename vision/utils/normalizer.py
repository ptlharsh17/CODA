import math


def normalize_landmarks(hand_landmarks):
    """
    Normalize hand landmarks by:
    1. Translating the wrist to the origin.
    2. Scaling using the wrist-to-middle-finger-MCP distance.
    """

    wrist = hand_landmarks.landmark[0]

    points = []

    for landmark in hand_landmarks.landmark:
        x = landmark.x - wrist.x
        y = landmark.y - wrist.y
        z = landmark.z - wrist.z

        points.append((x, y, z))

    # Reference distance:
    # Wrist (0) -> Middle Finger MCP (9)
    ref = points[9]

    scale = math.sqrt(
        ref[0] ** 2 +
        ref[1] ** 2 +
        ref[2] ** 2
    )

    if scale < 1e-6:
        scale = 1.0

    normalized = []

    for x, y, z in points:
        normalized.extend([
            x / scale,
            y / scale,
            z / scale
        ])

    return normalized