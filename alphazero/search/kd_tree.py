import math
import numpy as np

euclideanMetric = lambda x, y: math.sqrt(sum([(xi - yi)**2 for xi, yi in zip(x, y)]))


class KNearestResult:
    def __init__(self, k):
        assert k > 0
        self.items = [None] * k
        self.distances = [float('inf')] * k
        self.imin = 0
        self.imax = 0

    def tryadd(self, item, distance):
        if distance < self.distances[self.imax]:
            self.distances[self.imax] = distance
            self.items[self.imax] = item
            if distance < self.distances[self.imin]:
                self.imin = self.imax
            for i in range(len(self.items)):
                if self.distances[i] > self.distances[self.imax]:
                    self.imax = i

    def minimum_distance(self):
        return self.distances[self.imin]

    def maximum_distance(self):
        return self.distances[self.imax]

    def sorted_items(self):
        sorted_res = sorted(
            [(d, i) for (i, d) in zip(self.items, self.distances) if d != float('inf')],
            key=lambda x: x[0],
        )
        return [v[1] for v in sorted_res]


class Node:
    def __init__(self, points, splitdim=0):
        assert isinstance(points, (list, tuple))
        self.points = points
        self.splitdim = splitdim
        self.depth = 0
        self.splitvalue = None
        self.left = None
        self.right = None


class KDTree:
    def __init__(self, distanceMetric=euclideanMetric):
        self.root = None
        self.metric = distanceMetric
        self.partitionFn = lambda d, value, x: math.copysign(1, x[d] - value)
        self.minDistanceFn = lambda d, value, x: abs(x[d] - value)
        self.maxPointsPerNode = 10
        self.maxDepth = 0
        self.numNodes = 0

    def reset(self):
        self.__init__(self.metric)

    def locate(self, point):
        return self._locate(self.root, point)

    def _locate(self, node, point):
        if node.splitvalue is None:
            return node
        if self.partitionFn(node.splitdim, node.splitvalue, point) < 0:
            return self._locate(node.left, point)
        else:
            return self._locate(node.right, point)

    def set(self, points, data):
        self.maxDepth = 0
        self.numNodes = 1
        self.root = self.makeNode(list(zip(points, data)))
        self.recursive_split(self.root, optimize=True)

    def recursive_split(self, node, force=False, optimize=False):
        if not force and len(node.points) <= self.maxPointsPerNode:
            return 0
        if len(node.points) == 0:
            return 0
        if node.left is not None:
            raise RuntimeError("Attempting to split node already split")
        d = len(node.points[0][0])
        vmin, vmax = 0, 0
        if not optimize:
            for i in range(d):
                vmin = min(p[0][node.splitdim] for p in node.points)
                vmax = max(p[0][node.splitdim] for p in node.points)
                if vmin != vmax:
                    break
                node.splitdim = (node.splitdim + 1) % d
        else:
            rangemax = (0, 0)
            dimmax = 0
            for i in range(d):
                vmin = min(p[0][i] for p in node.points)
                vmax = max(p[0][i] for p in node.points)
                if vmax - vmin > rangemax[1] - rangemax[0]:
                    rangemax = (vmin, vmax)
                    dimmax = i
            node.splitdim = dimmax
            vmin, vmax = rangemax
        if vmin == vmax:
            return 0
        node.splitvalue = (vmin + vmax) * 0.5
        leftpts = []
        rightpts = []
        for p in node.points:
            if self.partitionFn(node.splitdim, node.splitvalue, p[0]) < 0:
                leftpts.append(p)
            else:
                rightpts.append(p)
        if len(leftpts) == 0 or len(rightpts) == 0:
            node.splitvalue = None
            return 0
        node.left = self.makeNode(leftpts, splitdim=(node.splitdim + 1) % d)
        node.right = self.makeNode(rightpts, splitdim=(node.splitdim + 1) % d)
        node.left.depth = node.depth + 1
        node.right.depth = node.depth + 1
        self.numNodes += 2
        self.maxDepth = max(self.maxDepth, node.depth + 1)
        d1 = self.recursive_split(node.left, force=False, optimize=optimize)
        d2 = self.recursive_split(node.right, force=False, optimize=optimize)
        node.points = []
        return 1 + max(d1, d2)

    def makeNode(self, pts, splitdim=None):
        if splitdim is None:
            return Node(pts)
        else:
            return Node(pts, splitdim=splitdim)

    def add(self, point, data):
        if self.root is None:
            self.root = self.makeNode([(point, data)])
            self.maxDepth = 0
            self.numNodes = 1
            return self.root
        else:
            node = self.locate(point)
            node.points.append((point, data))
            if self.recursive_split(node, optimize=False):
                return self._locate(node, point)
            else:
                return node

    def traverse(self, node, func):
        if node is not None:
            func(node)
            self.traverse(node.left, func)
            self.traverse(node.right, func)

    def _locate_with_parent(self, node, point):
        if node.splitvalue is None:
            return (node, None)
        if self.partitionFn(node.splitdim, node.splitvalue, point) < 0:
            n, p = self._locate_with_parent(node.left, point)
            if p is None:
                return n, node
            return n, p
        else:
            n, p = self._locate_with_parent(node.right, point)
            if p is None:
                return n, node
            return n, p

    def remove(self, point, data=None):
        n, parent = self._locate_with_parent(self.root, point)
        if n is None:
            return 0
        found = False
        for i, p in enumerate(n.points):
            if point == p[0] and (data is None or data == p[1]):
                del n.points[i]
                found = True
                break
        if len(n.points) == 0:
            if parent is not None:
                if parent.left.splitvalue is None and parent.right.splitvalue is None:
                    if parent.left == n:
                        parent.points = parent.right.points
                        parent.left = parent.right = None
                    else:
                        assert parent.right == n
                        parent.points = parent.left.points
                        parent.left = parent.right = None
                    parent.splitvalue = None
        return 1 if found else 0

    def _nearest(self, node, x, dmin, filter=None):
        if node.splitvalue is None:
            closest = None
            for p in node.points:
                if filter is not None and filter(*p):
                    continue
                d = self.metric(p[0], x)
                if d < dmin:
                    closest = p
                    dmin = d
            return (closest, dmin)
        if self.partitionFn(node.splitdim, node.splitvalue, x) < 0:
            dlo = 0
            dhi = self.minDistanceFn(node.splitdim, node.splitvalue, x)
        else:
            dhi = 0
            dlo = self.minDistanceFn(node.splitdim, node.splitvalue, x)
        if dhi > dmin:
            return self._nearest(node.left, x, dmin, filter)
        elif dlo > dmin:
            return self._nearest(node.right, x, dmin, filter)
        else:
            first, second = node.left, node.right
            if dlo > dhi:
                first, second = second, first
                dlo, dhi = dhi, dlo
            closest = None
            (fclosest, fd) = self._nearest(first, x, dmin, filter)
            if fd < dmin:
                closest, dmin = fclosest, fd
            if dhi < dmin:
                (sclosest, sd) = self._nearest(second, x, dmin, filter)
                if sd < dmin:
                    closest, dmin = sclosest, sd
            return (closest, dmin)

    def nearest(self, x, filter=None):
        if self.root is None:
            return []
        closest, dmin = self._nearest(self.root, x, float('inf'), filter)
        return closest

    def _knearest(self, node, x, res, filter=None):
        if node.splitvalue is None:
            for p in node.points:
                if filter is not None and filter(*p):
                    continue
                d = self.metric(p[0], x)
                res.tryadd(p, d)
            return res
        if self.partitionFn(node.splitdim, node.splitvalue, x) < 0:
            dlo = 0
            dhi = self.minDistanceFn(node.splitdim, node.splitvalue, x)
        else:
            dhi = 0
            dlo = self.minDistanceFn(node.splitdim, node.splitvalue, x)
        if dhi > res.maximum_distance():
            return self._knearest(node.left, x, res, filter)
        elif dlo > res.maximum_distance():
            return self._knearest(node.right, x, res, filter)
        else:
            first, second = node.left, node.right
            if dlo > dhi:
                first, second = second, first
                dlo, dhi = dhi, dlo
            res = self._knearest(first, x, res, filter)
            if dhi < res.maximum_distance():
                res = self._knearest(second, x, res, filter)
            return res

    def knearest(self, x, k, filter=None):
        if self.root is None:
            return []
        res = self._knearest(self.root, x, KNearestResult(k), filter)
        return res.sorted_items()

    def kernel_density(self, x, k, filter=None):
        if k > self.numNodes:
            k = self.numNodes
        knn = self.knearest(x, k, filter=filter)
        dim = len(x)
        sigma = 0.1
        density = 1 / (sigma * np.sqrt(np.pi)) * 1 / self.numNodes * sum(
            np.exp(-(self.metric(point[0], x) / sigma) ** 2)
            for point in knn
        )
        return density

    def knn_estimate(self, x, func, k=1, filter=None):
        if k > self.numNodes:
            k = self.numNodes
        knn = self.knearest(x, k, filter=filter)
        dens = lambda pt, x: pt[1].n / k
        density = sum(dens(point, x) for point in knn)
        total = sum(func(point[1]) * dens(point, x) for point in knn)
        return total, density

    def nearby_with_penalty(self, x, func, k=10, filter=None):
        if k > self.numNodes:
            k = self.numNodes
        knn = self.knearest(x, k, filter=filter)
        return max(func(point[0], point[1]) for point in knn)

    def exploration_bonus(self, x):
        return np.sqrt(self.numNodes) / (self.kernel_density(x, 5) + 0.01)

    def _neighbors(self, node, x, rad, results):
        if node.splitvalue is None:
            for p in node.points:
                d = self.metric(p[0], x)
                if d <= rad:
                    results.append(p)
            return
        if self.partitionFn(node.splitdim, node.splitvalue, x) < 0:
            dlo = 0
            dhi = self.minDistanceFn(node.splitdim, node.splitvalue, x)
        else:
            dhi = 0
            dlo = self.minDistanceFn(node.splitdim, node.splitvalue, x)
        if dhi <= rad:
            self._neighbors(node.right, x, rad, results)
        if dlo <= rad:
            self._neighbors(node.left, x, rad, results)

    def neighbors(self, x, rad):
        if self.root is None:
            return []
        retval = []
        self._neighbors(self.root, x, rad, retval)
        return retval


class KDTreeNode:
    def __init__(self, parent, points, lo, hi, env_lo, env_hi, splitdim=0, root_state=None):
        assert root_state is not None
        assert isinstance(points, (list, tuple))
        self.points = points
        self.splitdim = splitdim
        self.depth = 0
        self.splitvalue = None
        self.left = None
        self.right = None
        self.parent = parent
        self.n = 1
        self.lo = lo
        self.hi = hi
        self.env_lo = env_lo
        self.env_hi = env_hi
        self.bound = 10 ** 6
        self.scale = 10
        self.value_sum = 0
        self.value_num = 0
        for point in points:
            for dim in range(len(point[0])):
                assert point[0][dim] <= hi[dim], f"point[{dim}]={point[0][dim]} > hi={hi[dim]}"
                assert point[0][dim] >= lo[dim], f"point[{dim}]={point[0][dim]} < lo={lo[dim]}"
                assert lo[dim] < hi[dim]
        self.set_local_volume()

    def width(self, max_i, min_i, i):
        assert min_i >= self.env_lo[i]
        assert max_i >= self.env_lo[i]
        assert min_i <= self.env_hi[i]
        assert max_i <= self.env_hi[i]
        if self.env_lo[i] >= -self.bound and self.env_hi[i] <= self.bound:
            rv = (max_i - min_i) / (self.env_hi[i] - self.env_lo[i])
        elif self.env_lo[i] < -self.bound and self.env_hi[i] <= self.bound:
            rv = (
                np.exp((max_i - self.env_hi[i]) / self.scale) / self.scale
                - np.exp((min_i - self.env_hi[i]) / self.scale) / self.scale
            )
        elif self.env_lo[i] >= -self.bound and self.env_hi[i] > self.bound:
            rv = (
                np.exp((self.env_lo[i] - min_i) / self.scale) / self.scale
                - np.exp((self.env_lo[i] - max_i) / self.scale) / self.scale
            )
        else:
            if min_i == 0 or max_i == 0:
                sign = 0
            elif (min_i > 0 and max_i < 0) or (min_i < 0 and max_i > 0):
                sign = -1
            else:
                sign = 1
            if sign >= 0:
                rv = np.abs(
                    np.exp(-np.abs(max_i) / self.scale) / 2
                    - np.exp(-np.abs(min_i) / self.scale) / 2
                )
            else:
                rv = (
                    1
                    - np.exp(-np.abs(max_i) / self.scale) / 2
                    - np.exp(-np.abs(min_i) / self.scale) / 2
                )
        assert 0 <= rv <= 2, f"width out of range: {rv}"
        return rv

    def volume(self):
        widths = [self.width(self.hi[i], self.lo[i], i) for i in range(len(self.lo))]
        assert all(w < 10 for w in widths)
        v = np.prod(widths)
        if v == 0:
            v = 1e-8
        return v

    def set_local_volume(self):
        v = self.volume()
        for point in self.points:
            point[1].set_new_local_volume(self.lo, self.hi, v / len(self.points))

    def pass_volume(self):
        v = self.volume()
        for point in self.points:
            point[1].set_new_volume(self.lo, self.hi, v / len(self.points))

    def zero_volume(self):
        for point in self.points:
            point[1].set_new_volume(point[0], point[0], 1e-8)

    def update(self, V):
        self.value_sum += V
        self.value_num += 1

    def value(self):
        return (self.value_sum + 20 * sum(pt[1].r for pt in self.points)) / (
            self.value_num + len(self.points) + 1e-8
        )


class KDTreeVolume(KDTree):
    def __init__(self, distanceMetric=euclideanMetric, lo=None, hi=None, **kwargs):
        assert lo is not None
        assert hi is not None
        super().__init__(distanceMetric)
        self.lo = lo
        self.hi = hi
        self.root = None
        self.root_state = None
        self.numNodes = 0
        self.maxPointsPerNode = 1
        assert all(lo[dim] < hi[dim] for dim in range(len(lo)))

    def makeNode(self, parent, points, lo, hi, env_lo, env_hi, splitdim=0, root_state=None):
        return KDTreeNode(
            parent, points, lo, hi, env_lo, env_hi,
            splitdim=splitdim, root_state=root_state,
        )

    def reset(self):
        self.__init__(distanceMetric=self.metric, lo=self.lo, hi=self.hi)

    def locate(self, point, inc):
        return self._locate(self.root, point, inc)

    def _locate(self, node, point, inc):
        if node.splitvalue is None:
            return node
        if inc:
            node.n += 1
        if self.partitionFn(node.splitdim, node.splitvalue, point) < 0:
            return self._locate(node.left, point, inc)
        else:
            return self._locate(node.right, point, inc)

    def add(self, point, data):
        for i in range(len(self.lo)):
            assert self.lo[i] <= point[i] <= self.hi[i], (
                f"point[{i}]={point[i]} outside bounds [{self.lo[i]}, {self.hi[i]}]"
            )
        if self.root is None:
            self.root_state = point
            self.root = self.makeNode(
                None, [(point, data)], self.lo, self.hi, self.lo, self.hi,
                root_state=point,
            )
            self.maxDepth = 0
            self.numNodes = 1
            self.root.set_local_volume()
            return self.root
        else:
            node = self.locate(point, inc=True)
            node.points.append((point, data))
            if self.recursive_split(node, optimize=False, data=data):
                return self._locate(node, point, inc=False)
            else:
                return node

    def recursive_split(self, node, force=False, optimize=False, data=None):
        if not force and len(node.points) <= self.maxPointsPerNode:
            return 0
        if len(node.points) == 0:
            return 0
        if node.left is not None:
            raise RuntimeError("Attempting to split node already split")
        d = len(node.points[0][0])
        vmin, vmax = 0, 0
        if not optimize:
            for i in range(d):
                vmin = min(p[0][node.splitdim] for p in node.points)
                vmax = max(p[0][node.splitdim] for p in node.points)
                if vmin != vmax:
                    break
                node.splitdim = (node.splitdim + 1) % d
        else:
            rangemax = (0, 0)
            dimmax = 0
            for i in range(d):
                vmin = min(p[0][i] for p in node.points)
                vmax = max(p[0][i] for p in node.points)
                if vmax - vmin > rangemax[1] - rangemax[0]:
                    rangemax = (vmin, vmax)
                    dimmax = i
            node.splitdim = dimmax
            vmin, vmax = rangemax
        if vmin == vmax:
            return 0
        node.splitvalue = float((vmin + vmax) * 0.5)
        leftpts = [p for p in node.points if self.partitionFn(node.splitdim, node.splitvalue, p[0]) < 0]
        rightpts = [p for p in node.points if self.partitionFn(node.splitdim, node.splitvalue, p[0]) >= 0]
        if len(leftpts) == 0 or len(rightpts) == 0:
            node.splitvalue = None
            return 0
        assert node.volume() > 0
        new_bounds = self.newBounds(node.lo, node.hi, node.splitdim, node.splitvalue)
        node.left = self.makeNode(
            node, leftpts, new_bounds[0][0], new_bounds[0][1],
            self.lo, self.hi, splitdim=(node.splitdim + 1) % d,
            root_state=self.root_state,
        )
        node.right = self.makeNode(
            node, rightpts, new_bounds[1][0], new_bounds[1][1],
            self.lo, self.hi, splitdim=(node.splitdim + 1) % d,
            root_state=self.root_state,
        )
        assert node.left.volume() > 0
        assert node.right.volume() > 0
        node.left.pass_volume()
        node.right.pass_volume()
        node.left.depth = node.depth + 1
        node.right.depth = node.depth + 1
        self.numNodes += 2
        self.maxDepth = max(self.maxDepth, node.depth + 1)
        d1 = self.recursive_split(node.left, force=False, optimize=optimize, data=data)
        d2 = self.recursive_split(node.right, force=False, optimize=optimize, data=data)
        node.points = []
        return 1 + max(d1, d2)

    def newBounds(self, lo, hi, splitdim, splitvalue):
        assert all(lo[dim] < hi[dim] for dim in range(len(lo)))
        lo_2 = [(l if i != splitdim else splitvalue) for i, l in enumerate(lo)]
        hi_1 = [(h if i != splitdim else splitvalue) for i, h in enumerate(hi)]
        assert all(lo[dim] < hi_1[dim] for dim in range(len(lo)))
        assert all(lo_2[dim] < hi[dim] for dim in range(len(lo)))
        return ((lo, hi_1), (lo_2, hi))


# Backward-compatibility alias — prefer KDTreeVolume in new code
KDTreePolicyAlt = KDTreeVolume


class KDTreeValue(KDTreeVolume):
    def backprop(self, loc, V):
        node = self.locate(loc, inc=False)
        node.update(V)
        while node.parent is not None:
            node = node.parent
            node.update(V)

    def the_value_from_halfway_down(self, loc, separate_sums=False):
        node = self.locate(loc, inc=False)
        return self.halfway_down_value_of_kd_node(node, separate_sums=separate_sums)

    def halfway_down_value_of_kd_node(self, node, separate_sums=False):
        if separate_sums:
            return node.value_sum, node.value_num
        else:
            return node.value()

    def replace_kdnode_point(self, kdnode, new_point, new_entry):
        old_points = kdnode.points
        kdnode.points = [(new_point, new_entry)]
        kdnode.pass_volume()
        for point in old_points:
            point[1].set_new_volume(point[0], point[0], 1e-8)
