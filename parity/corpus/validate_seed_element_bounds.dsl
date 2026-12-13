search synth
noise(_seed: 0, speed: 1).write(o0)
noise(_seed: 4294967295, speed: 1).write(o1)
noise(_seed: 4294967296).write(o2)
noise(_seed: -1).write(o3)
noise(_seed: 1.5).write(o4)
noise(_seed: "5").write(o5)
render(o0)
