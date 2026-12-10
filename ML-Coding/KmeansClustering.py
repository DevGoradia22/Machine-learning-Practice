import numpy as np


def assign_points(X, centers):
    """Return the index of the nearest center for every point."""
    labels = np.zeros(len(X), dtype=int)
    for i, point in enumerate(X):
        distances = [np.sum((point - center) ** 2) for center in centers]
        labels[i] = np.argmin(distances)
    return labels


def kmeans(X, k, max_iterations=100, tolerance=1e-4, seed=0):
    X = np.asarray(X, dtype=float)  # float so the means aren't rounded to ints

    # 1. Pick k distinct random points as the starting centers
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(len(X), k, replace=False)]

    for _ in range(max_iterations):
        # 2. Assign: each point joins its nearest center
        labels = assign_points(X, centers)

        # 3. Update: move each center to the mean of its points
        new_centers = centers.copy()
        for c in range(k):
            points_in_c = X[labels == c]
            if len(points_in_c) > 0:  # empty cluster: leave its center where it is
                new_centers[c] = points_in_c.mean(axis=0)

        # 4. Stop once the centers barely move
        shift = np.linalg.norm(new_centers - centers)
        centers = new_centers
        if shift < tolerance:
            break

    # Labels for the final centers
    return centers, assign_points(X, centers)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    X = np.vstack([
        rng.normal(0, 0.5, (50, 2)),  # blob around (0, 0)
        rng.normal(5, 0.5, (50, 2)),  # blob around (5, 5)
    ])
    centers, labels = kmeans(X, k=2)
    print("centers:\n", centers.round(2))
    print("points per cluster:", np.bincount(labels))
