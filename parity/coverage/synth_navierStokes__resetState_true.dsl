search synth

noise(
  type: hermite,
  ridges: true,
  speed: 30,
  colorMode: mono
)
  .write(o0)

navierStokes(forceTex: read(o0), dyeDecay: 98, inputForce: 0.5, inputIntensity: 10, resetState: true)
  .write(o1)

render(o1)
