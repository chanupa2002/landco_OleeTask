def calculate_price(perches: float) -> dict:
    base = 0
    if perches <= 50:
        base = perches * 90000
    elif perches <= 100:
        base = (50 * 90000) + ((perches - 50) * 75000)
    else:
        base = (50 * 90000) + (50 * 75000) + ((perches - 100) * 60000)

    stamp_duty = base * 0.04
    legal_fee = 35000
    title_search = 10000

    total = base + stamp_duty + legal_fee + title_search

    return {
        "base_price": base,
        "stamp_duty": stamp_duty,
        "legal_fee": legal_fee,
        "title_search": title_search,
        "total_price": total
    }
