class Value:
    def __init__(self, data, _parents=(), _op=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_parents)
        self._op = _op
    def __repr__(self):
        def fmt(x):
            return int(x) if float(x).is_integer() else round(x, 4)
        return f"Value(data={fmt(self.data)}, grad={fmt(self.grad)})"
    def __add__(self, other):
        out = Value(data = self.data + other.data, _parents = (self, other), _op = '+')
        def _backward():
            self.grad += out.grad; other.grad += out.grad
        out._backward = _backward
        return out
    def __mul__(self, other):
        out = Value(data = self.data * other.data, _parents = (self, other), _op = '*')
        def _backward():
            self.grad += other.data * out.grad; other.grad += self.data * out.grad
        out._backward = _backward
        return out
    def relu(self):
        out = Value(data = 0 if self.data <= 0 else self.data, _parents = (self,), _op = 'ReLU')
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out
    def backward(self):
        self.grad = 1
        topological_order, visited = [], set()
        def build_topo(v): # via Depth-First Search (DFS)
            if v not in visited:
                visited.add(v)
                for parent in v._prev:
                    build_topo(parent)
                topological_order.append(v)
        build_topo(self) # post-order DFS: parents are listed before nodes that depend on them
        for v in reversed(topological_order):
            v._backward()