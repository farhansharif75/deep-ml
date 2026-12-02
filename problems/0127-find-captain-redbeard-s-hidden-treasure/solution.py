def find_treasure(start_x: float) -> float:
    """
    Find the x-coordinate where f(x) = x^4 - 3x^3 + 2 is minimized.

  Returns:
        float: The x-coordinate of the minimum point.
    """
    for i in range(100):
      slope = 4 * start_x ** 3 - 9 * start_x ** 2
      start_x -= 0.08 * slope
    return start_x