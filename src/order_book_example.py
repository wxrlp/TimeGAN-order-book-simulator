from decimal import Decimal


def main() -> None:
    bids = [(Decimal("100.00"), 120), (Decimal("99.99"), 80)]
    asks = [(Decimal("100.02"), 90), (Decimal("100.03"), 150)]

    best_bid = bids[0][0]
    best_ask = asks[0][0]
    spread = best_ask - best_bid
    mid_price = (best_bid + best_ask) / 2

    print(f"Best bid: ${best_bid:.2f}")
    print(f"Best ask: ${best_ask:.2f}")
    print(f"Spread: ${spread:.2f}")
    print(f"Mid-price: ${mid_price:.2f}")


if __name__ == "__main__":
    main()
