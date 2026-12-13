search synth
seed 5
noise(seed: 3).write(o0)
noise(seed: () => seed + 1).write(o1)
render(o0)
