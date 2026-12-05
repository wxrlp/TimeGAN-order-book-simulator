from collections import Counter
from random import Random

"""
If two consecutive 2-cent spreads were followed by a 4-cent spread once and a 6-cent
spread once, then the model would assign each outcome a probabilty of 50% starting from 
two 2-cents. Small markov model
"""


History = tuple[int, int]
SpreadModel = dict[History, Counter[int]]
# An ordered pair of spreads, such as (2, 2). The model maps each history to its
# own counter.
# For example, the counter for
# (2, 2) will hold one occurrence of 4 and one occurence of 6






def fit_spread_model(spreads: list[int]) -> SpreadModel:
    """Learns which spread values followed each two-spread history and how often they occured"""

    model: SpreadModel = {}

    for first, second, next_spread in zip(spreads, spreads[1:], spreads[2:]):
        """
        For [2, 2, 4, 2, 2, 6], zipping gives the triplets (2, 2, 4), (2, 4, 2), (4, 2, 2), and (2, 2, 6). 
        The first two values are the input history while the third one is the outcome that we learn to predict
        """
        history = (first, second)
        counts = model.setdefault(history, Counter())
        counts[next_spread] += 1

    return model


def sample_next_spread(model: SpreadModel, history: History, rng: Random) -> int:
    counts = model[history]
    return rng.choices(list(counts), weights=list(counts.values()), k=1)[0]
    


def main() -> None:
    training_spreads = [2, 2, 4, 2, 2, 6]
    model = fit_spread_model(training_spreads)

    history = (2, 2)
    counts = model[history]
    assert counts == {4: 1, 6: 1}

    total = sum(counts.values())
    for spread, count in counts.items():
        print(f"Next spread of {spread} cents has probability {count / total:.0%}")

    sampled_spread = sample_next_spread(model, history, Random(42))
    assert sampled_spread in counts
    print(f"Sampled next spread: {sampled_spread} cents")


if __name__ == "__main__":
    main()