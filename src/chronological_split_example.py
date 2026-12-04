def make_windows(snapshots: list[int], size: int) -> list[list[int]]:
    """
    With snapshots [0, 1, 2] and a size of 2, the loop starts at 0
    and takes snapshots[0:2], giving [0, 1]. Then it starts at 1 and takes
    snapshots[1:3], giving [1, 2]. These are windows. 
    """
    
    windows = []

    for start in range(len(snapshots) - size + 1):
        stop = start + size
        windows.append(snapshots[start:stop])

    return windows


def main() -> None:
    snapshots = list(range(9))

    training = snapshots[:3]
    validation = snapshots[3:6]
    test = snapshots[6:]

    training_windows = make_windows(training, size=2)
    validation_windows = make_windows(validation, size=2)
    test_windows = make_windows(test, size=2)

    assert training_windows == [[0, 1], [1, 2]]
    assert validation_windows == [[3, 4], [4, 5]]
    assert test_windows == [[6, 7], [7, 8]]

    print(f"Training windows:   {training_windows}")
    print(f"Validation windows: {validation_windows}")
    print(f"Test windows:       {test_windows}")

if __name__ == "__main__":
    main()