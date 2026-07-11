import * as sdf from '@typegpu/sdf';
import { tgpu, common, d, std } from 'typegpu';
import * as m from 'wgpu-matrix';

import { randf } from '@typegpu/noise';
import { CameraController } from './camera.ts';
import { HitInfo, ObjectType, Ray, rayMarchLayout, sampleLayout } from './dataTypes.ts';
import {
  beerLambert,
  createBackgroundTexture,
  createTextures,
  fresnelSchlick,
  intersectBox,
} from './utils.ts';
import { TAAResolver } from './taa.ts';
import {
  AO_BIAS,
  AO_INTENSITY,
  AO_RADIUS,
  AO_STEPS,
  GROUND_ALBEDO,
  JELLY_IOR,
  MAX_DIST,
  MAX_STEPS,
  SURF_DIST,
} from './constants.ts';
import { defineControls } from '../../common/defineControls.ts';

const root = await tgpu.init({
  device: {
    optionalFeatures: ['timestamp-query'],
  },
});

const presentationFormat = navigator.gpu.getPreferredCanvasFormat();
const canvas = document.querySelector('canvas') as HTMLCanvasElement;
const context = root.configureContext({ canvas, alphaMode: 'premultiplied' });

const hasTimestampQuery = root.enabledFeatures.has('timestamp-query');

// ---------------------------------------------------------------------------
// "Liquid Button" (after devbymansi): three clear-acrylic pills resting on a
// transparent glass plate over a white studio floor, seen from high above.
// Pressing a pill FLIPS it 180° around its long axis; it lands filled with
// colored liquid and the scene atmosphere follows. Press again to flip back.
// Rows (top → bottom on screen): Sleep, Do Not Disturb, Personal.
// ---------------------------------------------------------------------------

const ROW_Z = [-0.34, 0, 0.34];
// Live-tunable composition (Shift / Tilt / Lift sliders in the control panel).
let rowShift = 0.38;
let rowX = [-rowShift, 0, rowShift];
let liftAmount = 0.1;
const BTN_HALF_W = 0.54;
const BTN_HALF_D = 0.1;
const BTN_HALF_H = 0.032;
const BTN_ROUND = 0.026;
const BTN_REST_Y = 0.095;

const TRAY_HALF = d.vec2f(0.95, 0.72);
const TRAY_CORNER = 0.3;
const TRAY_CENTER_Y = 0.018;
const TRAY_HALF_H = 0.012;
const TRAY_ROUND = 0.005;

const CLEAR_PILL = { r: 0.985, g: 0.985, b: 0.99 };
const FROST_IDLE = 0.03;
const FROST_ACTIVE = 0.1;
const TRAY_FROST = 0.01;

const OBJ_TRAY = 3;

const NEUTRAL_ATMOSPHERE = {
  lightDir: [0.2, -0.62, 0.5],
  lightColor: [0.98, 0.98, 1.0],
  ambientColor: [0.72, 0.72, 0.74],
  ambientIntensity: 0.8,
  exposure: 1.8,
};

const MODES = [
  {
    label: 'Sleep',
    color: { r: 0.38, g: 0.6, b: 1.0 },
    atmosphere: {
      lightDir: [0.28, -0.5, 0.58],
      lightColor: [0.38, 0.48, 0.85],
      ambientColor: [0.11, 0.14, 0.3],
      ambientIntensity: 0.6,
      exposure: 0.95,
    },
  },
  {
    label: 'Do Not Disturb',
    color: { r: 1.0, g: 0.16, b: 0.14 },
    atmosphere: {
      lightDir: [0.19, -0.3, 0.72],
      lightColor: [0.55, 0.12, 0.1],
      ambientColor: [0.07, 0.03, 0.03],
      ambientIntensity: 0.5,
      exposure: 0.85,
    },
  },
  {
    label: 'Personal',
    color: { r: 1.0, g: 0.58, b: 0.14 },
    atmosphere: {
      lightDir: [-0.22, -0.6, 0.48],
      lightColor: [1.0, 0.92, 0.75],
      ambientColor: [0.74, 0.66, 0.52],
      ambientIntensity: 0.74,
      exposure: 1.45,
    },
  },
];

const Atmosphere = d.struct({
  lightDir: d.vec3f,
  lightColor: d.vec3f,
  ambientColor: d.vec3f,
  ambientIntensity: d.f32,
  exposure: d.f32,
});

let qualityScale = 1.0;
let [width, height] = [canvas.width * qualityScale, canvas.height * qualityScale];

let textures = createTextures(root, width, height);
let backgroundTexture = createBackgroundTexture(root, width, height);

const filteringSampler = root.createSampler({
  magFilter: 'linear',
  minFilter: 'linear',
});

// Near-overhead camera with a slight diagonal twist and a tighter lens —
// matches the reference's top-down look with gentle perspective. Elevation is
// live-tunable via the Tilt slider; yaw and distance stay fixed.
const CAMERA_TARGET = d.vec3f(0, 0, 0.02);
const CAMERA_UP = d.vec3f(0, 1, 0);
const CAMERA_FOV = Math.PI / 5;
const CAMERA_RADIUS = 5.1;
const CAMERA_YAW = Math.atan2(0.22, 0.5);

function cameraPosForTilt(tiltDeg: number) {
  const el = (tiltDeg * Math.PI) / 180;
  return d.vec3f(
    CAMERA_RADIUS * Math.cos(el) * Math.sin(CAMERA_YAW),
    CAMERA_RADIUS * Math.sin(el),
    CAMERA_RADIUS * Math.cos(el) * Math.cos(CAMERA_YAW),
  );
}

let cameraPos = cameraPosForTilt(82);

const camera = new CameraController(
  root,
  cameraPos,
  CAMERA_TARGET,
  CAMERA_UP,
  CAMERA_FOV,
  width,
  height,
);
const cameraUniform = camera.cameraUniform;

const atmosphereUniform = root.createUniform(Atmosphere, {
  lightDir: std.normalize(d.vec3f(...(NEUTRAL_ATMOSPHERE.lightDir as [number, number, number]))),
  lightColor: d.vec3f(...(NEUTRAL_ATMOSPHERE.lightColor as [number, number, number])),
  ambientColor: d.vec3f(...(NEUTRAL_ATMOSPHERE.ambientColor as [number, number, number])),
  ambientIntensity: NEUTRAL_ATMOSPHERE.ambientIntensity,
  exposure: NEUTRAL_ATMOSPHERE.exposure,
});

// Entries 0..2, per pill: x = squash, y = glow, z = row z, w = row x offset.
// Entries 3..5, per pill: x = cos(flip), y = sin(flip), z = lift, w unused.
const buttonsUniform = root.createUniform(
  d.arrayOf(d.vec4f, 6),
  [
    ...ROW_Z.map((z, i) => d.vec4f(1, 0, z, rowX[i])),
    ...ROW_Z.map(() => d.vec4f(1, 0, 0, 0)),
  ],
);

// Per pill: rgb = current glass/liquid color, w = frostiness.
const buttonColorsUniform = root.createUniform(
  d.arrayOf(d.vec4f, 3),
  MODES.map(() => d.vec4f(CLEAR_PILL.r, CLEAR_PILL.g, CLEAR_PILL.b, FROST_IDLE)),
);

const randomUniform = root.createUniform(d.vec2f);
const blurEnabledUniform = root.createUniform(d.u32);

// Label textures, one layer per pill: icon (left) + label + dots (right),
// all drawn white; the shader picks the ink color.
const LABEL_W = 768;
const LABEL_H = 192;

const labelTexture = root
  .createTexture({
    size: [LABEL_W, LABEL_H, 3],
    format: 'rgba8unorm',
  })
  .$usage('sampled', 'render');

function drawIcon(ctx: CanvasRenderingContext2D, index: number, cx: number, cy: number) {
  ctx.save();
  ctx.fillStyle = 'white';
  if (index === 0) {
    // Bed: headboard, mattress, legs.
    ctx.beginPath();
    ctx.roundRect(cx - 38, cy - 26, 10, 46, 4);
    ctx.fill();
    ctx.beginPath();
    ctx.roundRect(cx - 32, cy - 4, 68, 22, 9);
    ctx.fill();
    ctx.fillRect(cx - 36, cy + 18, 8, 12);
    ctx.fillRect(cx + 26, cy + 18, 8, 12);
  } else if (index === 1) {
    // Crescent moon.
    ctx.beginPath();
    ctx.arc(cx, cy, 26, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalCompositeOperation = 'destination-out';
    ctx.beginPath();
    ctx.arc(cx + 15, cy - 9, 24, 0, Math.PI * 2);
    ctx.fill();
  } else {
    // Person: head + shoulders.
    ctx.beginPath();
    ctx.arc(cx, cy - 13, 13, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.roundRect(cx - 20, cy + 3, 40, 26, 18);
    ctx.fill();
  }
  ctx.restore();
}

async function fillLabels() {
  const cnv = document.createElement('canvas');
  cnv.width = LABEL_W;
  cnv.height = LABEL_H;
  const ctx = cnv.getContext('2d');
  if (!ctx) {
    throw new Error('Failed to get 2D context');
  }

  const fontFor = (size: number) =>
    `600 ${size}px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif`;

  const images: ImageBitmap[] = [];
  for (let i = 0; i < MODES.length; i++) {
    ctx.clearRect(0, 0, LABEL_W, LABEL_H);

    drawIcon(ctx, i, 104, 96);

    // Three dots near the far end.
    ctx.fillStyle = 'white';
    for (let k = 0; k < 3; k++) {
      ctx.beginPath();
      ctx.arc(600 + k * 26, 62, 5.5, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    let size = 64;
    ctx.font = fontFor(size);
    while (ctx.measureText(MODES[i].label).width > 400 && size > 20) {
      size -= 4;
      ctx.font = fontFor(size);
    }
    ctx.fillText(MODES[i].label, 384, 98);

    images.push(await createImageBitmap(cnv));
  }
  labelTexture.write(images);
}
await fillLabels();
const labelsView = labelTexture.createView(d.texture2dArray(d.f32));

const getRay = (ndc: d.v2f) => {
  'use gpu';
  const clipPos = d.vec4f(ndc.x, ndc.y, -1.0, 1.0);

  const invView = cameraUniform.$.viewInv;
  const invProj = cameraUniform.$.projInv;

  const viewPos = invProj.mul(clipPos);
  const viewPosNormalized = d.vec4f(viewPos.xyz.div(viewPos.w), 1.0);

  const worldPos = invView.mul(viewPosNormalized);

  const rayOrigin = invView.columns[3].xyz;
  const rayDir = std.normalize(worldPos.xyz.sub(rayOrigin));

  return Ray({
    origin: rayOrigin,
    direction: rayDir,
  });
};

// World position → pill-frame position (undo lift, flip rotation about the
// pill's long x-axis, then center on the row).
const toPillFrame = (position: d.v3f, index: number) => {
  'use gpu';
  const state = buttonsUniform.$[index];
  const flip = buttonsUniform.$[index + 3];
  const local = position.sub(d.vec3f(state.w, BTN_REST_Y + flip.z, state.z));
  return d.vec3f(
    local.x,
    local.y * flip.x + local.z * flip.y,
    -local.y * flip.y + local.z * flip.x,
  );
};

// Rounded pill slab with squash-and-widen, evaluated in the pill frame.
const buttonDistAt = (position: d.v3f, index: number) => {
  'use gpu';
  const state = buttonsUniform.$[index];
  const squash = state.x;
  const widen = 1.0 + (1.0 - squash) * 0.5;
  const p = toPillFrame(position, index);
  const q = d.vec3f(p.x / widen, p.y / squash, p.z / widen);
  const footprint = sdf.sdRoundedBox2d(q.xz, d.vec2f(BTN_HALF_W, BTN_HALF_D), BTN_HALF_D);
  const dist = sdf.opExtrudeY(q, footprint, BTN_HALF_H) - BTN_ROUND;
  return dist * std.min(squash, widen);
};

const buttonsDist = (position: d.v3f) => {
  'use gpu';
  let minDist = d.f32(1e9);
  for (let i = 0; i < 3; i++) {
    minDist = std.min(minDist, buttonDistAt(position, i));
  }
  return minDist;
};

// Thin transparent plate the pills rest on.
const trayDist = (position: d.v3f) => {
  'use gpu';
  const local = position.sub(d.vec3f(0, TRAY_CENTER_Y, 0));
  const footprint = sdf.sdRoundedBox2d(local.xz, TRAY_HALF, TRAY_CORNER);
  return sdf.opExtrudeY(local, footprint, TRAY_HALF_H) - TRAY_ROUND;
};

const glassDist = (position: d.v3f) => {
  'use gpu';
  return std.min(buttonsDist(position), trayDist(position));
};

const getMainSceneDist = (position: d.v3f) => {
  'use gpu';
  return sdf.sdPlane(position, d.vec3f(0, 1, 0), 0.0);
};

const getSceneDist = (position: d.v3f) => {
  'use gpu';
  const hitInfo = HitInfo();
  hitInfo.distance = getMainSceneDist(position);
  hitInfo.objectType = ObjectType.BACKGROUND;

  const tray = trayDist(position);
  if (tray < hitInfo.distance) {
    hitInfo.distance = tray;
    hitInfo.objectType = OBJ_TRAY;
  }

  for (let i = 0; i < 3; i++) {
    const dist = buttonDistAt(position, i);
    if (dist < hitInfo.distance) {
      hitInfo.distance = dist;
      hitInfo.objectType = ObjectType.SLIDER;
      hitInfo.t = d.f32(i);
    }
  }
  return hitInfo;
};

// Glass doesn't occlude light — AO considers the floor only, so the ground
// beneath the tray and pills stays bright and refraction reads clear.
const getSceneDistForAO = (position: d.v3f) => {
  'use gpu';
  return getMainSceneDist(position);
};

const sdfSlot = tgpu.slot<(pos: d.v3f) => number>();

const getNormalFromSdf = tgpu.fn(
  [d.vec3f, d.f32],
  d.vec3f,
)((position, epsilon) => {
  'use gpu';
  const k = d.vec3f(1, -1, 0);

  const offset1 = k.xyy.mul(epsilon);
  const offset2 = k.yyx.mul(epsilon);
  const offset3 = k.yxy.mul(epsilon);
  const offset4 = k.xxx.mul(epsilon);

  const sample1 = offset1.mul(sdfSlot.$(position.add(offset1)));
  const sample2 = offset2.mul(sdfSlot.$(position.add(offset2)));
  const sample3 = offset3.mul(sdfSlot.$(position.add(offset3)));
  const sample4 = offset4.mul(sdfSlot.$(position.add(offset4)));

  const gradient = sample1.add(sample2).add(sample3).add(sample4);

  return std.normalize(gradient);
});

const getNormalGlassSdf = getNormalFromSdf.with(sdfSlot, glassDist);

const getNormalGlass = (pos: d.v3f) => {
  'use gpu';
  return getNormalGlassSdf(pos, 0.002);
};

const getNormalMain = (_position: d.v3f) => {
  'use gpu';
  return d.vec3f(0, 1, 0);
};

const sqLength = (a: d.v3f) => {
  'use gpu';
  return std.dot(a, a);
};

const getFakeShadow = (position: d.v3f, lightDir: d.v3f): d.v3f => {
  'use gpu';
  let shadow = d.vec3f(1);

  // Tray: faint dark edge line plus a wide, airy soft shadow under the plate.
  const trayFoot = sdf.sdRoundedBox2d(position.xz, TRAY_HALF, TRAY_CORNER);
  const edgeLine = std.saturate(1 - std.abs(trayFoot) * 26);
  shadow = shadow.mul(std.mix(1.0, 0.93, edgeLine));
  const traySoft = 1.0 - std.smoothstep(-0.06, 0.34, trayFoot);
  shadow = shadow.mul(std.mix(1.0, 0.955, traySoft));

  // Two-layer pill shadows, offset away from the light: a tight contact
  // shadow plus a wide feathered ambient one — soft and airy like the
  // reference. Neutral gray at rest, tinted by the liquid while active.
  const shadowShift = 0.16;
  for (let i = 0; i < 3; i++) {
    const state = buttonsUniform.$[i];
    const pillColor = buttonColorsUniform.$[i];
    const flip = buttonsUniform.$[i + 3];
    const widen = 1.0 + (1.0 - state.x) * 0.5;
    // A lifted (mid-flip) pill's shadow softens and drifts with the light.
    const liftSpread = 1.0 + flip.z * 3.0;
    const shadowCenter = d
      .vec2f(state.w, state.z)
      .sub(d.vec2f(lightDir.x, lightDir.z).mul(shadowShift * liftSpread));
    const dist = sdf.sdRoundedBox2d(
      position.xz.sub(shadowCenter),
      d.vec2f(BTN_HALF_W * widen, BTN_HALF_D * widen),
      BTN_HALF_D * widen,
    );
    const contact = (1.0 - std.smoothstep(0.0, 0.09, dist)) / liftSpread;
    const ambient = 1.0 - std.smoothstep(-0.04, 0.4, dist);
    const tint = std.mix(d.vec3f(0.72), pillColor.rgb.mul(0.6), state.y);
    shadow = shadow.mul(std.mix(d.vec3f(1), tint, contact * 0.3 + ambient * 0.14));
  }
  return shadow;
};

const calculateAO = (position: d.v3f, normal: d.v3f) => {
  'use gpu';
  let totalOcclusion = d.f32(0.0);
  let sampleWeight = d.f32(1.0);
  const stepDistance = AO_RADIUS / AO_STEPS;

  for (let i = 1; i <= AO_STEPS; i++) {
    const sampleHeight = stepDistance * d.f32(i);
    const samplePosition = position.add(normal.mul(sampleHeight));
    const distanceToSurface = getSceneDistForAO(samplePosition) - AO_BIAS;
    const occlusionContribution = std.max(0.0, sampleHeight - distanceToSurface);
    totalOcclusion += occlusionContribution * sampleWeight;
    sampleWeight *= 0.5;
    if (totalOcclusion > AO_RADIUS / AO_INTENSITY) {
      break;
    }
  }

  const rawAO = 1.0 - (AO_INTENSITY * totalOcclusion) / AO_RADIUS;
  return std.saturate(rawAO);
};

const calculateLighting = (hitPosition: d.v3f, normal: d.v3f, rayOrigin: d.v3f) => {
  'use gpu';
  const atmosphere = atmosphereUniform.$;
  const lightDir = std.neg(atmosphere.lightDir);

  const fakeShadow = getFakeShadow(hitPosition, lightDir);
  const diffuse = std.max(std.dot(normal, lightDir), 0.0);

  const viewDir = std.normalize(rayOrigin.sub(hitPosition));
  const reflectDir = std.reflect(std.neg(lightDir), normal);
  const specularFactor = std.max(std.dot(viewDir, reflectDir), 0) ** 10;
  const specular = atmosphere.lightColor.mul(specularFactor * 0.25);

  const baseColor = d.vec3f(0.97);

  const directionalLight = baseColor.mul(atmosphere.lightColor).mul(diffuse).mul(fakeShadow);
  const ambientLight = baseColor.mul(atmosphere.ambientColor).mul(atmosphere.ambientIntensity);

  const finalSpecular = specular.mul(fakeShadow);

  return std.saturate(directionalLight.add(ambientLight).add(finalSpecular));
};

const applyAO = (litColor: d.v3f, hitPosition: d.v3f, normal: d.v3f) => {
  'use gpu';
  const ao = calculateAO(hitPosition, normal);
  const finalColor = litColor.mul(ao);
  return d.vec4f(finalColor, 1.0);
};

const rayMarchNoJelly = (rayOrigin: d.v3f, rayDirection: d.v3f) => {
  'use gpu';
  let distanceFromOrigin = d.f32();
  let hit = d.f32();

  for (let i = 0; i < 6; i++) {
    const p = rayOrigin.add(rayDirection.mul(distanceFromOrigin));
    hit = getMainSceneDist(p);
    distanceFromOrigin += hit;
    if (distanceFromOrigin > MAX_DIST || hit < SURF_DIST * 10) {
      break;
    }
  }

  if (distanceFromOrigin < MAX_DIST) {
    return renderBackground(
      rayOrigin,
      rayDirection,
      distanceFromOrigin,
      std.select(d.f32(), 0.87, blurEnabledUniform.$ === 1),
    ).rgb;
  }
  return d.vec3f(1.2);
};

const renderBackground = (
  rayOrigin: d.v3f,
  rayDirection: d.v3f,
  backgroundHitDist: number,
  offset: number,
) => {
  'use gpu';
  const hitPosition = rayOrigin.add(rayDirection.mul(backgroundHitDist));

  const originYBound = std.saturate(rayOrigin.y + 0.01);
  const posOffset = hitPosition.add(
    d.vec3f(0, 1, 0).mul(offset * (originYBound / (1.0 + originYBound)) * (1 + randf.sample() / 2)),
  );
  const newNormal = getNormalMain(posOffset);

  // Fake bounce lighting: the active pill spills its color onto nearby ground.
  let bounceLight = d.vec3f();
  for (let i = 0; i < 3; i++) {
    const state = buttonsUniform.$[i];
    const pillColor = buttonColorsUniform.$[i].rgb;
    const nearestX = std.clamp(
      hitPosition.x - state.w,
      -BTN_HALF_W * 0.75,
      BTN_HALF_W * 0.75,
    );
    const sqDist = sqLength(hitPosition.sub(d.vec3f(nearestX + state.w, 0, state.z)));
    const strength = (1 / (sqDist * 22 + 1)) * (state.y * 0.4);
    bounceLight = bounceLight.add(pillColor.mul(strength));
  }

  const litColor = calculateLighting(posOffset, newNormal, rayOrigin);
  const backgroundColor = applyAO(GROUND_ALBEDO.mul(litColor), posOffset, newNormal).add(
    d.vec4f(bounceLight, 0),
  );

  // Gentle studio vignette: bright center, softly darker toward the edges.
  const vignette = 1.0 - 0.12 * std.saturate(std.length(hitPosition.xz) * 0.4 - 0.22);

  return d.vec4f(backgroundColor.rgb.mul(vignette), 1.0);
};

const shadeGlass = (
  hitPosition: d.v3f,
  rayDirection: d.v3f,
  objectType: number,
  buttonIndex: number,
) => {
  'use gpu';
  const isTray = objectType === OBJ_TRAY;

  let glassColor = d.vec4f(CLEAR_PILL.r, CLEAR_PILL.g, CLEAR_PILL.b, TRAY_FROST);
  let glow = d.f32();
  if (!isTray) {
    glassColor = d.vec4f(buttonColorsUniform.$[buttonIndex]);
    glow = buttonsUniform.$[buttonIndex].y;
  }
  const frost = glassColor.w;

  const N = getNormalGlass(hitPosition);
  const I = rayDirection;
  const cosi = std.min(1.0, std.max(0.0, std.dot(std.neg(I), N)));
  const F = fresnelSchlick(cosi, d.f32(1.0), d.f32(JELLY_IOR));

  const atmosphere = atmosphereUniform.$;
  const lightDir = std.neg(atmosphere.lightDir);

  // Reflection environment in the spirit of the original jelly-slider code:
  // a vertical gradient (dark toward the horizon, bright studio above). Side
  // walls reflect the dark band, tops reflect the bright ceiling — that
  // fresnel-weighted contrast is what makes glass read as glass.
  const reflectDir = std.reflect(I, N);
  const envGrad = std.saturate(reflectDir.y * 1.5 + 0.3);
  const envDark = atmosphere.ambientColor.mul(atmosphere.ambientIntensity * 0.35);
  const envBright = atmosphere.lightColor.mul(1.15);
  const streak = std.max(0.0, std.dot(reflectDir, lightDir)) ** 90;
  const reflection = std
    .mix(envDark, envBright, envGrad)
    .add(atmosphere.lightColor.mul(streak * 2.0));

  const eta = 1.0 / JELLY_IOR;
  const k = 1.0 - eta * eta * (1.0 - cosi * cosi);
  let refractedColor = d.vec3f();
  if (k > 0.0) {
    const refrDir = std.normalize(std.add(I.mul(eta), N.mul(eta * cosi - std.sqrt(k))));
    const p = hitPosition.add(refrDir.mul(SURF_DIST * 2.0));
    const exitPos = p.add(refrDir.mul(SURF_DIST * 2.0));

    const env = rayMarchNoJelly(exitPos, refrDir);

    const density = d.f32(14.0);
    const absorb = d.vec3f(1.0).sub(glassColor.rgb).mul(density);
    const T = beerLambert(absorb.mul(0.9), 0.08);

    // Liquid rim glow: the fill brightens toward silhouette edges.
    const rim = (1.0 - cosi) ** 2;
    const scatter = glassColor.rgb.mul(glow * (0.35 + rim * 2.4));

    // Frost tint nudged cool, like real acrylic; follows the scene's tone.
    const frostTint = atmosphere.ambientColor
      .mul(atmosphere.ambientIntensity)
      .add(atmosphere.lightColor.mul(0.45))
      .mul(d.vec3f(0.985, 0.995, 1.015));
    refractedColor = std.mix(env.mul(T), frostTint, frost).add(scatter);
  }

  // Original composition: pure fresnel blend of reflection and refraction —
  // no additive sheens or faked rims sitting on top of the transparency.
  let glass = std.add(reflection.mul(F), refractedColor.mul(1 - F));

  // Icon + label + dots ride the pill through the flip (both faces).
  if (!isTray) {
    const flip = buttonsUniform.$[buttonIndex + 3];
    const p = toPillFrame(hitPosition, buttonIndex);
    const vSign = std.select(d.f32(-1), d.f32(1), flip.x >= 0.0);
    const u = (p.x + BTN_HALF_W) / (BTN_HALF_W * 2);
    const v = (p.z * vSign + BTN_HALF_D) / (BTN_HALF_D * 2);
    if (N.y > 0.35 && u > 0 && u < 1 && v > 0 && v < 1) {
      const labelSample = std.textureSampleLevel(
        labelsView.$,
        filteringSampler.$,
        d.vec2f(u, v),
        buttonIndex,
        0,
      );
      // Ink stays black on Sleep and Personal even when active; only the
      // Do Not Disturb fill flips its ink to white.
      const whiteInk = std.select(d.f32(0), d.f32(1), buttonIndex === 1);
      const inkColor = std.mix(d.vec3f(0.13, 0.13, 0.16), d.vec3f(1.05), glow * whiteInk);
      const ink = labelSample.w * std.saturate((N.y - 0.35) / 0.3) * 0.94;
      glass = std.mix(glass, inkColor, ink);
    }
  }

  return d.vec4f(glass, 1.0);
};

const rayMarch = (rayOrigin: d.v3f, rayDirection: d.v3f, _uv: d.v2f) => {
  'use gpu';
  let totalSteps = d.u32();

  let backgroundDist = d.f32();
  for (let i = 0; i < MAX_STEPS; i++) {
    const p = rayOrigin.add(rayDirection.mul(backgroundDist));
    const hit = getMainSceneDist(p);
    backgroundDist += hit;
    if (hit < SURF_DIST) {
      break;
    }
  }
  const background = renderBackground(rayOrigin, rayDirection, backgroundDist, d.f32());

  // One box around the tray + pills (with room for the flip lift).
  const glassMin = d.vec3f(-1.0, -0.05, -0.92);
  const glassMax = d.vec3f(1.0, 0.5, 0.92);

  const intersection = intersectBox(rayOrigin, rayDirection, glassMin, glassMax);

  if (!intersection.hit) {
    return background;
  }

  let distanceFromOrigin = std.max(d.f32(0.0), intersection.tMin);

  for (let i = 0; i < MAX_STEPS; i++) {
    if (totalSteps >= MAX_STEPS) {
      break;
    }

    const currentPosition = rayOrigin.add(rayDirection.mul(distanceFromOrigin));

    const hitInfo = getSceneDist(currentPosition);
    distanceFromOrigin += hitInfo.distance;
    totalSteps++;

    if (hitInfo.distance < SURF_DIST) {
      const hitPosition = rayOrigin.add(rayDirection.mul(distanceFromOrigin));

      if (hitInfo.objectType === ObjectType.BACKGROUND) {
        break;
      }

      return shadeGlass(hitPosition, rayDirection, hitInfo.objectType, d.u32(hitInfo.t));
    }

    if (distanceFromOrigin > backgroundDist) {
      break;
    }
  }

  return background;
};

const raymarchFn = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})(({ uv }) => {
  randf.seed2(randomUniform.$.mul(uv));

  const ndc = d.vec2f(uv.x * 2 - 1, -(uv.y * 2 - 1));
  const ray = getRay(ndc);

  const color = rayMarch(ray.origin, ray.direction, uv);
  return d.vec4f(std.tanh(color.rgb.mul(atmosphereUniform.$.exposure)), 1);
});

const fragmentMain = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})((input) => {
  return std.textureSample(sampleLayout.$.currentTexture, filteringSampler.$, input.uv);
});

const rayMarchPipeline = root.createRenderPipeline({
  vertex: common.fullScreenTriangle,
  fragment: raymarchFn,
  targets: { format: 'rgba8unorm' },
});

const renderPipeline = root.createRenderPipeline({
  vertex: common.fullScreenTriangle,
  fragment: fragmentMain,
  targets: { format: presentationFormat },
});

// ---------------------------------------------------------------------------
// Interaction: flip springs, liquid-fill easing, atmosphere easing, picking.
// activeMode -1 = no mode selected (all pills clear, neutral scene).
// ---------------------------------------------------------------------------

let activeMode = -1;
const springs = MODES.map(() => ({ squash: 1, velocity: 0 }));
const flips = MODES.map(() => ({ theta: 0, target: 0, velocity: 0 }));
const glows: number[] = MODES.map(() => 0);
const pillColors = MODES.map(() => ({ ...CLEAR_PILL, frost: FROST_IDLE }));

function cloneAtmosphere(a: typeof NEUTRAL_ATMOSPHERE) {
  return {
    lightDir: [...a.lightDir],
    lightColor: [...a.lightColor],
    ambientColor: [...a.ambientColor],
    ambientIntensity: a.ambientIntensity,
    exposure: a.exposure,
  };
}
const currentAtmosphere = cloneAtmosphere(NEUTRAL_ATMOSPHERE);

function setMode(index: number) {
  activeMode = activeMode === index ? -1 : index;
  flips[index].target += Math.PI;
  springs[index].velocity = -3.0;
}

(window as unknown as { __setMode?: (i: number) => void }).__setMode = setMode;
(window as unknown as { __debug?: () => unknown }).__debug = () => ({
  activeMode,
  atm: JSON.parse(JSON.stringify(currentAtmosphere)),
  glows: [...glows],
  flips: flips.map((f) => ({ theta: f.theta, target: f.target })),
});

// Pointer picking: unproject to a ray, intersect the pill plane, match rows.
function pickButton(clientX: number, clientY: number): number | null {
  const rect = canvas.getBoundingClientRect();
  const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
  const ndcY = -(((clientY - rect.top) / rect.height) * 2 - 1);

  const view = m.mat4.lookAt(cameraPos, CAMERA_TARGET, CAMERA_UP, m.mat4.create());
  const proj = m.mat4.perspective(
    CAMERA_FOV,
    rect.width / rect.height,
    0.1,
    10,
    m.mat4.create(),
  );
  const invViewProj = m.mat4.invert(m.mat4.mul(proj, view, m.mat4.create()), m.mat4.create());

  const nearPoint = m.vec4.transformMat4([ndcX, ndcY, -1, 1], invViewProj, m.vec4.create());
  const px = nearPoint[0] / nearPoint[3];
  const py = nearPoint[1] / nearPoint[3];
  const pz = nearPoint[2] / nearPoint[3];

  const dir = [px - cameraPos.x, py - cameraPos.y, pz - cameraPos.z];
  if (Math.abs(dir[1]) < 1e-6) return null;

  const t = (BTN_REST_Y - cameraPos.y) / dir[1];
  if (t < 0) return null;
  const hitX = cameraPos.x + dir[0] * t;
  const hitZ = cameraPos.z + dir[2] * t;

  let nearest: number | null = null;
  let nearestDist = Number.POSITIVE_INFINITY;
  ROW_Z.forEach((z, i) => {
    const dist = Math.abs(hitZ - z);
    if (dist < 0.3 && Math.abs(hitX - rowX[i]) < BTN_HALF_W + 0.22 && dist < nearestDist) {
      nearestDist = dist;
      nearest = i;
    }
  });
  return nearest;
}

canvas.addEventListener('mousedown', (e) => {
  const picked = pickButton(e.clientX, e.clientY);
  if (picked !== null) {
    setMode(picked);
  }
});
canvas.addEventListener('mousemove', (e) => {
  canvas.style.cursor = pickButton(e.clientX, e.clientY) !== null ? 'pointer' : 'default';
});
canvas.addEventListener('touchstart', (e) => {
  e.preventDefault();
  const touch = e.touches[0];
  const picked = pickButton(touch.clientX, touch.clientY);
  if (picked !== null) {
    setMode(picked);
  }
});

let lastTimestamp: number | null = null;
let frameCount = 0;
const taaResolver = new TAAResolver(root, width, height);

let attributionDismissed = false;
const attributionElement = document.getElementById('attribution') as HTMLDivElement;

function dismissAttribution() {
  if (!attributionDismissed && attributionElement) {
    attributionElement.style.opacity = '0';
    attributionElement.style.pointerEvents = 'none';
    attributionDismissed = true;
  }
}

canvas.addEventListener('mousedown', dismissAttribution, { once: true });
canvas.addEventListener('touchstart', dismissAttribution, { once: true });
canvas.addEventListener('wheel', dismissAttribution, { once: true });

function createBindGroups() {
  return {
    rayMarch: root.createBindGroup(rayMarchLayout, {
      backgroundTexture: backgroundTexture.sampled,
    }),
    render: [0, 1].map((frame) =>
      root.createBindGroup(sampleLayout, {
        currentTexture: taaResolver.getResolvedTexture(frame),
      }),
    ),
  };
}

let bindGroups = createBindGroups();

const SPRING_STIFFNESS = 110;
const SPRING_DAMPING = 8;
const FLIP_STIFFNESS = 70;
const FLIP_DAMPING = 10.5;

function lerp(a: number, b: number, t: number) {
  return a + (b - a) * t;
}

let animationFrameHandle: number;
function render(timestamp: number) {
  frameCount++;
  camera.jitter();
  const deltaTime = Math.min(lastTimestamp !== null ? (timestamp - lastTimestamp) * 0.001 : 0, 0.1);
  lastTimestamp = timestamp;

  randomUniform.write(d.vec2f((Math.random() - 0.5) * 2, (Math.random() - 0.5) * 2));

  // Flip + press springs + glow + liquid-fill easing per pill.
  const springDt = Math.min(deltaTime, 0.033);
  const glowEase = Math.min(1, deltaTime * 5);
  for (let i = 0; i < 3; i++) {
    const spring = springs[i];
    const accel = -SPRING_STIFFNESS * (spring.squash - 1) - SPRING_DAMPING * spring.velocity;
    spring.velocity += accel * springDt;
    spring.squash = Math.min(1.45, Math.max(0.45, spring.squash + spring.velocity * springDt));

    const flip = flips[i];
    const flipAccel = -FLIP_STIFFNESS * (flip.theta - flip.target) - FLIP_DAMPING * flip.velocity;
    flip.velocity += flipAccel * springDt;
    flip.theta += flip.velocity * springDt;

    glows[i] = lerp(glows[i], i === activeMode ? 1 : 0, glowEase);

    const targetColor = i === activeMode ? MODES[i].color : CLEAR_PILL;
    const targetFrost = i === activeMode ? FROST_ACTIVE : FROST_IDLE;
    pillColors[i].r = lerp(pillColors[i].r, targetColor.r, glowEase);
    pillColors[i].g = lerp(pillColors[i].g, targetColor.g, glowEase);
    pillColors[i].b = lerp(pillColors[i].b, targetColor.b, glowEase);
    pillColors[i].frost = lerp(pillColors[i].frost, targetFrost, glowEase);
  }
  buttonsUniform.write([
    ...ROW_Z.map((z, i) => d.vec4f(springs[i].squash, glows[i], z, rowX[i])),
    ...flips.map((f) =>
      d.vec4f(Math.cos(f.theta), Math.sin(f.theta), Math.abs(Math.sin(f.theta)) * liftAmount, 0),
    ),
  ]);
  buttonColorsUniform.write(
    pillColors.map((c) => d.vec4f(c.r, c.g, c.b, c.frost)),
  );

  // Atmosphere easing toward the active mode (or back to neutral).
  const target = activeMode >= 0 ? MODES[activeMode].atmosphere : NEUTRAL_ATMOSPHERE;
  const atmosphereEase = Math.min(1, deltaTime * 3.5);
  for (let c = 0; c < 3; c++) {
    currentAtmosphere.lightDir[c] = lerp(currentAtmosphere.lightDir[c], target.lightDir[c], atmosphereEase);
    currentAtmosphere.lightColor[c] = lerp(currentAtmosphere.lightColor[c], target.lightColor[c], atmosphereEase);
    currentAtmosphere.ambientColor[c] = lerp(currentAtmosphere.ambientColor[c], target.ambientColor[c], atmosphereEase);
  }
  currentAtmosphere.ambientIntensity = lerp(currentAtmosphere.ambientIntensity, target.ambientIntensity, atmosphereEase);
  currentAtmosphere.exposure = lerp(currentAtmosphere.exposure, target.exposure, atmosphereEase);

  const dirLength = Math.hypot(...currentAtmosphere.lightDir) || 1;
  atmosphereUniform.write({
    lightDir: d.vec3f(
      currentAtmosphere.lightDir[0] / dirLength,
      currentAtmosphere.lightDir[1] / dirLength,
      currentAtmosphere.lightDir[2] / dirLength,
    ),
    lightColor: d.vec3f(...(currentAtmosphere.lightColor as [number, number, number])),
    ambientColor: d.vec3f(...(currentAtmosphere.ambientColor as [number, number, number])),
    ambientIntensity: currentAtmosphere.ambientIntensity,
    exposure: currentAtmosphere.exposure,
  });

  const currentFrame = frameCount % 2;

  rayMarchPipeline
    .withColorAttachment({
      view: textures[currentFrame].sampled,
      loadOp: 'clear',
      storeOp: 'store',
    })
    .draw(3);

  taaResolver.resolve(textures[currentFrame].sampled, frameCount, currentFrame);

  renderPipeline
    .withColorAttachment({ view: context })
    .with(bindGroups.render[currentFrame])
    .draw(3);

  animationFrameHandle = requestAnimationFrame(render);
}

function handleResize() {
  [width, height] = [canvas.width * qualityScale, canvas.height * qualityScale];
  camera.updateProjection(CAMERA_FOV, width, height);
  textures = createTextures(root, width, height);
  backgroundTexture = createBackgroundTexture(root, width, height);
  taaResolver.resize(width, height);
  frameCount = 0;

  bindGroups = createBindGroups();
}

const resizeObserver = new ResizeObserver(() => {
  handleResize();
});
resizeObserver.observe(canvas);

animationFrameHandle = requestAnimationFrame(render);

// #region Example controls and cleanup

async function autoSetQuaility() {
  if (!hasTimestampQuery) {
    return 0.5;
  }

  const targetFrameTime = 5;
  const tolerance = 2.0;
  let resolutionScale = 0.3;
  let lastTimeMs = 0;

  const measurePipeline = rayMarchPipeline.withPerformanceCallback((start, end) => {
    lastTimeMs = Number(end - start) / 1e6;
  });

  for (let i = 0; i < 8; i++) {
    const testTexture = root
      .createTexture({
        size: [canvas.width * resolutionScale, canvas.height * resolutionScale],
        format: 'rgba8unorm',
      })
      .$usage('render');

    measurePipeline
      .withColorAttachment({
        view: testTexture,
        loadOp: 'clear',
        storeOp: 'store',
      })
      .with(
        root.createBindGroup(rayMarchLayout, {
          backgroundTexture: backgroundTexture.sampled,
        }),
      )
      .draw(3);

    await root.device.queue.onSubmittedWorkDone();
    testTexture.destroy();

    if (Math.abs(lastTimeMs - targetFrameTime) < tolerance) {
      break;
    }

    const adjustment = lastTimeMs > targetFrameTime ? -0.1 : 0.1;
    resolutionScale = Math.max(0.3, Math.min(1.0, resolutionScale + adjustment));
  }

  console.log(`Auto-selected quality scale: ${resolutionScale.toFixed(2)}`);
  return resolutionScale;
}

export const controls = defineControls({
  Quality: {
    initial: 'Auto',
    options: ['Auto', 'Very Low', 'Low', 'Medium', 'High', 'Ultra'],
    onSelectChange: (value) => {
      if (value === 'Auto') {
        void autoSetQuaility().then((scale) => {
          qualityScale = scale;
          handleResize();
        });
        return;
      }

      const qualityMap: { [key: string]: number } = {
        'Very Low': 0.3,
        Low: 0.5,
        Medium: 0.7,
        High: 0.85,
        Ultra: 1.0,
      };

      qualityScale = qualityMap[value] || 0.5;
      handleResize();
    },
  },
  Shift: {
    initial: 0.38,
    min: 0,
    max: 0.8,
    step: 0.01,
    onSliderChange: (v) => {
      rowShift = v;
      rowX = [-rowShift, 0, rowShift];
    },
  },
  Tilt: {
    initial: 82,
    min: 30,
    max: 88,
    step: 1,
    onSliderChange: (v) => {
      cameraPos = cameraPosForTilt(v);
      camera.updateView(cameraPos, CAMERA_TARGET, CAMERA_UP);
    },
  },
  Lift: {
    initial: 0.1,
    min: 0,
    max: 0.3,
    step: 0.005,
    onSliderChange: (v) => {
      liftAmount = v;
    },
  },
  Blur: {
    initial: false,
    onToggleChange: (v) => {
      blurEnabledUniform.write(d.u32(v));
    },
  },
});

export function onCleanup() {
  cancelAnimationFrame(animationFrameHandle);
  resizeObserver.disconnect();
  root.destroy();
}

// #endregion
