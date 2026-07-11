# Liquid Buttons

A WebGPU raymarched recreation of [@devbymansi's Liquid Button](https://x.com/devbymansi) concept: three clear-acrylic pill buttons that flip 180° when pressed, fill with colored liquid, and shift the entire scene's lighting to match.

![Liquid Buttons preview](media/preview.gif)

Built on top of a [TypeGPU](https://typegpu.com) jelly-physics example, repurposed from a drag slider into three independent flip buttons.

## What it does

Three pill buttons — **Sleep**, **Do Not Disturb**, **Personal** — sit in an overlapping diagonal cascade on a transparent glass tray, seen from a near-overhead studio camera.

Click a pill and it flips 180° around its long axis with spring physics, landing filled with colored liquid while the whole scene's atmosphere eases to match:

| Mode | Liquid | Atmosphere |
|---|---|---|
| **Sleep** | Blue | Scene darkens into a blue night |
| **Do Not Disturb** | Red | Scene blacks out to a red alert |
| **Personal** | Amber | Scene turns warm and sunny |

Click the same pill again to flip it back and return the scene to its neutral bright-studio state. Icon, label, and a three-dot glyph are inked directly onto the glass and ride through the flip — ink stays **black** on Sleep and Personal even when active; only Do Not Disturb's ink flips to white.

## Glass material

The pills are shaded with a fresnel-weighted blend of reflection and refraction — no faked overlays. The reflection environment is a vertical gradient (dark near the horizon, bright above, tinted by the current atmosphere), so fresnel naturally produces dark side walls and bright tops, the same way real glass reads. Ambient occlusion deliberately ignores the glass geometry so the floor beneath it stays bright and refraction never darkens into a false shadow.

## Run it

```bash
npm install
npm run dev
```

Open the printed `localhost` URL. **Requires a WebGPU-capable browser** — Chrome/Edge 113+, or Safari 26+. There's no fallback; unsupported browsers show an error overlay.

## Live controls

The panel in the top-right exposes render quality and three composition sliders:

- **Shift** — diagonal stagger distance between the three pills
- **Tilt** — camera elevation (orbits from near-overhead down to a low three-quarter view)
- **Lift** — how high a pill rises off the tray mid-flip

## Stack

Vite + TypeScript + [`typegpu`](https://www.npmjs.com/package/typegpu) + `@typegpu/noise` + `@typegpu/sdf` + `wgpu-matrix`. All shader logic lives in `src/examples/rendering/jelly-slider/` as TypeGPU TGSL, compiled to WGSL by `unplugin-typegpu`.

## Credits

- Design reference: [devbymansi](https://x.com/devbymansi) — "Liquid Button"
- Jelly-physics engine base: the [TypeGPU](https://typegpu.com) jelly slider example, itself inspired by [Voicu Apostol](https://x.com/cerpow/status/1964953851603358112)

## License

MIT
