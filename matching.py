"""One-to-one assignments shared by the competition metrics."""
import math


def box_iou(a, b):
    """Compute IoU for two validated (x, y, width, height) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    width = min(ax + aw, bx + bw) - max(ax, bx)
    height = min(ay + ah, by + bh) - max(ay, by)
    if width <= 0 or height <= 0:
        return 0.0
    area_a, area_b = aw * ah, bw * bh
    intersection = min(width * height, area_a, area_b)
    union = (area_a - intersection) + area_b
    if math.isfinite(union):
        return intersection / union
    scale = max(area_a, area_b)
    overlap = intersection / scale
    return overlap / (area_a / scale + area_b / scale - overlap)


def maximum_weight_assignment(weights):
    """Return pairs of row and column indices with positive weight.

    The rectangular Hungarian algorithm minimizes negated weights. Zero-weight
    edges let unused rows or columns take part without affecting the optimum.
    """
    if not weights or not weights[0]:
        return []
    rows, cols = len(weights), len(weights[0])
    if rows > cols:
        return [(column, row) for row, column in maximum_weight_assignment(list(zip(*weights)))]

    row_potential = [0] * (rows + 1)
    col_potential = [0] * (cols + 1)
    assigned_row = [0] * (cols + 1)
    predecessor = [0] * (cols + 1)
    for row in range(1, rows + 1):
        assigned_row[0] = row
        column = 0
        slack = [float("inf")] * (cols + 1)
        visited = [False] * (cols + 1)
        # Follow the cheapest alternating path to an unassigned column.
        while True:
            visited[column] = True
            current_row = assigned_row[column]
            distance = float("inf")
            next_column = 0
            for candidate in range(1, cols + 1):
                if visited[candidate]:
                    continue
                cost = (-weights[current_row - 1][candidate - 1]
                        - row_potential[current_row] - col_potential[candidate])
                if cost < slack[candidate]:
                    slack[candidate] = cost
                    predecessor[candidate] = column
                if slack[candidate] < distance:
                    distance = slack[candidate]
                    next_column = candidate
            for candidate in range(cols + 1):
                if visited[candidate]:
                    row_potential[assigned_row[candidate]] += distance
                    col_potential[candidate] -= distance
                else:
                    slack[candidate] -= distance
            column = next_column
            if assigned_row[column] == 0:
                break
        while column:
            previous = predecessor[column]
            assigned_row[column] = assigned_row[previous]
            column = previous

    return [(row - 1, col - 1) for col, row in enumerate(assigned_row[1:], 1)
            if row and weights[row - 1][col - 1] > 0]


def match_overlaps(overlaps, threshold):
    """Maximize eligible match count first, then total IoU."""
    if not overlaps:
        return []
    # Total IoU can never exceed the smaller side of the assignment.
    match_bonus = min(len(overlaps), len(overlaps[0])) + 1
    weights = [[match_bonus + iou if iou >= threshold else 0 for iou in row]
               for row in overlaps]
    return maximum_weight_assignment(weights)
