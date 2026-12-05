from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class TopOfBook:
    """A TopOfBook stores one price and one quantity on each side.
    For example, a bid of 10000 with 120 shares means buyers are offering 100$ for 120 shares.
    frozen=True makes the record immutable after creation
    """
    bid_cents: int
    ask_cents: int
    bid_shares: int
    ask_shares: int

    @property # Allows us to write current.spread_cents instead of current.spread_cents()
    def spread_cents(self) -> int:
        """Computes the spread from a book's two quote prices"""
        return self.ask_cents - self.bid_cents


@dataclass(frozen=True)
class Transition:
    """
    Describes how to build the next book. It stores the bid change, the next spread, and
    the two next quantities. Storing a bid change lets us apply a move learned near 100.00 dollars
    to a current bid near $101.00. 
    """
    bid_change_cents: int
    next_spread_cents: int
    next_bid_shares: int
    next_ask_shares: int


def fit_transitions(training: list[TopOfBook]) -> dict[int, list[Transition]]:
    """Learns a list of observed transitions for each starting spread"""
    transitions: dict[int, list[Transition]] = {}
    # Dictionary will group transitions by their current spread

    # Pairs each book with the one immediately after it. Three books give us two transitions
    for current, following in zip(training, training[1:]):
        transition = Transition(
            bid_change_cents=following.bid_cents - current.bid_cents,
            next_spread_cents=following.spread_cents,
            next_bid_shares=following.bid_shares,
            next_ask_shares=following.ask_shares,
        )
        # Adds the transition under the starting spread. Repeated transitions each get an entry
        transitions.setdefault(current.spread_cents, []).append(transition)

    return transitions


def sample_next_book(model: dict[int, list[Transition]], current: TopOfBook, rng: Random) -> TopOfBook:
    """Draws a transition for the current spread, or from all transitions if it is unseen"""
    candidates = model.get(current.spread_cents)
    if candidates is None:
        # If we never saw this starting spread, draw from all the transitions we did see
        candidates = [
            transition
            for transitions in model.values()
            for transition in transitions
        ]

    if not candidates:
        raise ValueError("At least two training books are needed to sample a transition")

    # Draws the bid change, spread and both quantities together from one observed step
    transition = rng.choice(candidates)
    next_bid = current.bid_cents + transition.bid_change_cents
    if next_bid <= 0:
        raise ValueError("The sampled transition produced a nonpositive bid price")

    # Adding the next spread to the new bid gives us the new ask
    return TopOfBook(
        bid_cents=next_bid,
        ask_cents=next_bid + transition.next_spread_cents,
        bid_shares=transition.next_bid_shares,
        ask_shares=transition.next_ask_shares,
    )


def main() -> None:
    """Fits the model on three example books and checks a seen and an unseen spread"""
    training = [
        TopOfBook(bid_cents=10000, ask_cents=10002, bid_shares=120, ask_shares=90),
        TopOfBook(bid_cents=10001, ask_cents=10004, bid_shares=100, ask_shares=60),
        TopOfBook(bid_cents=10000, ask_cents=10002, bid_shares=110, ask_shares=80),
    ]
    model = fit_transitions(training)

    # Starts at $101.00 with a 2 cent spread. The only transition from that spread moves the bid up 1 cent
    current = TopOfBook(bid_cents=10100, ask_cents=10102, bid_shares=90, ask_shares=75)
    generated = sample_next_book(model, current, Random(42))

    assert generated == TopOfBook(
        bid_cents=10101, ask_cents=10104, bid_shares=100, ask_shares=60
    )

    # A 4 cent starting spread has no entry in the model, so this draw uses both transitions
    unseen = TopOfBook(bid_cents=10100, ask_cents=10104, bid_shares=90, ask_shares=75)
    fallback_book = sample_next_book(model, unseen, Random(42))
    assert fallback_book == TopOfBook(
        bid_cents=10101, ask_cents=10104, bid_shares=100, ask_shares=60
    )

    print(f"Seen spread (2 cents): {generated}")
    print(f"Unseen spread (4 cents): {fallback_book}")


if __name__ == "__main__":
    main()
