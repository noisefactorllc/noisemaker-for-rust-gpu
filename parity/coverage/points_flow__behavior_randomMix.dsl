search synth, points, render
noise(seed: 1, scaleX: 50, scaleY: 50).pointsEmit(stateSize: 128).flow(behavior: randomMix).pointsRender().write(o0)
render(o0)
