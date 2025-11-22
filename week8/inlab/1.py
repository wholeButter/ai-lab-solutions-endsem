import numpy as np

def value_iteration(r_s, gamma=0.9, epsilon=1e-4):
    rows, cols = 3, 4
    V = np.zeros((rows, cols))

    # terminal states
    V[0, 3] = 1
    V[1, 3] = -1

    actions = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # L, D, R, U

    while True:
        delta = 0
        V_old = V.copy()

        for r in range(rows):
            for c in range(cols):

                # skip terminal and wall
                if (r, c) in [(0, 3), (1, 3), (1, 1)]:
                    continue

                action_values = []

                for action in actions:

                    val = 0

                    # intended move (0.8)
                    rr = r + action[0]
                    cc = c + action[1]
                    if 0 <= rr < rows and 0 <= cc < cols and (rr, cc) != (1, 1):
                        val += 0.8 * (r_s + gamma * V_old[rr, cc])
                    else:
                        val += 0.8 * (r_s + gamma * V_old[r, c])

                    # left slip (0.1)
                    left = (action[1], -action[0])
                    rr = r + left[0]
                    cc = c + left[1]
                    if 0 <= rr < rows and 0 <= cc < cols and (rr, cc) != (1, 1):
                        val += 0.1 * (r_s + gamma * V_old[rr, cc])
                    else:
                        val += 0.1 * (r_s + gamma * V_old[r, c])

                    # right slip (0.1)
                    right = (-action[1], action[0])
                    rr = r + right[0]
                    cc = c + right[1]
                    if 0 <= rr < rows and 0 <= cc < cols and (rr, cc) != (1, 1):
                        val += 0.1 * (r_s + gamma * V_old[rr, cc])
                    else:
                        val += 0.1 * (r_s + gamma * V_old[r, c])

                    action_values.append(val)

                V[r, c] = max(action_values)
                delta = max(delta, abs(V[r, c] - V_old[r, c]))

        if delta < epsilon:
            break

    return V

cases = {
    "(a) r(s) = -2": -2,
    "(b) r(s) = 0.1": 0.1,
    "(c) r(s) = -0.02": -0.02,
    "(d) r(s) = 1": 1
}

for name, r_s in cases.items():
    print("\n" + name)
    print(value_iteration(r_s))
