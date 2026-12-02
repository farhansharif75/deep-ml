def matrix_dot_vector(a: list[list[int|float]], b: list[int|float]) -> list[int|float]:
    if len(a[0]) != len(b) : return -1
    return [sum([row_elem * b_elem for row_elem, b_elem in zip(row, b)]) for row in a]