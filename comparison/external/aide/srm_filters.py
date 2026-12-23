from __future__ import annotations

import numpy as np


FILTER_CLASS_1 = [
    np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 1, 0], [0, -1, 0], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 1], [0, -1, 0], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [1, -1, 0], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [0, -1, 0], [1, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [0, -1, 0], [0, 1, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float32),
]

FILTER_CLASS_2 = [
    np.array([[1, 0, 0], [0, -2, 0], [0, 0, 1]], dtype=np.float32),
    np.array([[0, 1, 0], [0, -2, 0], [0, 1, 0]], dtype=np.float32),
    np.array([[0, 0, 1], [0, -2, 0], [1, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=np.float32),
]

FILTER_CLASS_3 = [
    np.array(
        [
            [-1, 0, 0, 0, 0],
            [0, 3, 0, 0, 0],
            [0, 0, -3, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, -1, 0, 0],
            [0, 0, 3, 0, 0],
            [0, 0, -3, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, 0, 0, -1],
            [0, 0, 0, 3, 0],
            [0, 0, -3, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1, -3, 3, -1],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, -3, 0, 0],
            [0, 0, 0, 3, 0],
            [0, 0, 0, 0, -1],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, -3, 0, 0],
            [0, 0, 3, 0, 0],
            [0, 0, -1, 0, 0],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, -3, 0, 0],
            [0, 3, 0, 0, 0],
            [-1, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [-1, 3, -3, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ),
]

FILTER_EDGE_3X3 = [
    np.array([[-1, 2, -1], [2, -4, 2], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 2, -1], [0, -4, 2], [0, 2, -1]], dtype=np.float32),
    np.array([[0, 0, 0], [2, -4, 2], [-1, 2, -1]], dtype=np.float32),
    np.array([[-1, 2, 0], [2, -4, 0], [-1, 2, 0]], dtype=np.float32),
]

FILTER_EDGE_5X5 = [
    np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, -2, 2, -1],
            [0, 0, 8, -6, 2],
            [0, 0, -12, 8, -2],
            [0, 0, 8, -6, 2],
            [0, 0, -2, 2, -1],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [-1, 2, -2, 0, 0],
            [2, -6, 8, 0, 0],
            [-2, 8, -12, 0, 0],
            [2, -6, 8, 0, 0],
            [-1, 2, -2, 0, 0],
        ],
        dtype=np.float32,
    ),
]

SQUARE_3X3 = np.array(
    [[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32
)
SQUARE_5X5 = np.array(
    [
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ],
    dtype=np.float32,
)

ALL_NORMALIZED_HPF_LIST = (
    FILTER_CLASS_1
    + [item / 2 for item in FILTER_CLASS_2]
    + [item / 3 for item in FILTER_CLASS_3]
    + [item / 4 for item in FILTER_EDGE_3X3]
    + [item / 12 for item in FILTER_EDGE_5X5]
    + [SQUARE_3X3 / 4, SQUARE_5X5 / 12]
)
