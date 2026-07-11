import { d } from 'typegpu';

const canvas = document.querySelector('canvas') as HTMLCanvasElement;
const errorBox = document.getElementById('error') as HTMLDivElement;

function showError(err: unknown) {
  errorBox.style.display = 'block';
  errorBox.textContent = err instanceof Error ? `${err.message}\n\n${err.stack ?? ''}` : String(err);
}

// The docs site host normally keeps the canvas buffer in sync with its
// displayed size — replicate that here, before the example module loads.
function fitCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
  canvas.height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
}
fitCanvas();
new ResizeObserver(fitCanvas).observe(canvas);

type AnyControl = Record<string, unknown>;

function vecToHex(v: { x: number; y: number; z: number }) {
  const c = (n: number) =>
    Math.round(Math.max(0, Math.min(1, n)) * 255)
      .toString(16)
      .padStart(2, '0');
  return `#${c(v.x)}${c(v.y)}${c(v.z)}`;
}

function hexToVec(hex: string) {
  return d.vec3f(
    parseInt(hex.slice(1, 3), 16) / 255,
    parseInt(hex.slice(3, 5), 16) / 255,
    parseInt(hex.slice(5, 7), 16) / 255,
  );
}

function buildControls(controls: Record<string, AnyControl | false>) {
  const panel = document.getElementById('controls') as HTMLDivElement;

  for (const [name, param] of Object.entries(controls)) {
    if (!param) continue;
    const label = document.createElement('label');
    const span = document.createElement('span');
    span.textContent = name;
    label.appendChild(span);

    if ('onSelectChange' in param) {
      const select = document.createElement('select');
      for (const opt of param.options as (string | number)[]) {
        const o = document.createElement('option');
        o.value = String(opt);
        o.textContent = String(opt);
        select.appendChild(o);
      }
      select.value = String(param.initial);
      select.addEventListener('change', () =>
        (param.onSelectChange as (v: string) => void)(select.value),
      );
      label.appendChild(select);
    } else if ('onSliderChange' in param) {
      const input = document.createElement('input');
      input.type = 'range';
      input.min = String((param.min as number) ?? 0);
      input.max = String((param.max as number) ?? 1);
      input.step = String((param.step as number) ?? 0.01);
      input.value = String(param.initial);
      input.addEventListener('input', () =>
        (param.onSliderChange as (v: number) => void)(Number(input.value)),
      );
      label.appendChild(input);
    } else if ('onColorChange' in param) {
      const input = document.createElement('input');
      input.type = 'color';
      input.value = vecToHex(param.initial as { x: number; y: number; z: number });
      input.addEventListener('input', () =>
        (param.onColorChange as (v: d.v3f) => void)(hexToVec(input.value)),
      );
      label.appendChild(input);
    } else if ('onToggleChange' in param) {
      const input = document.createElement('input');
      input.type = 'checkbox';
      input.checked = Boolean(param.initial);
      input.addEventListener('change', () =>
        (param.onToggleChange as (v: boolean) => void)(input.checked),
      );
      label.appendChild(input);
    } else if ('onButtonClick' in param) {
      const button = document.createElement('button');
      button.textContent = name;
      button.addEventListener('click', () => (param.onButtonClick as () => void)());
      label.replaceChildren(button);
    } else {
      continue;
    }

    panel.appendChild(label);
  }
}

if (!navigator.gpu) {
  showError(
    'WebGPU is not available in this browser. Use Chrome/Edge (or Safari 18+ on macOS 15+).',
  );
} else {
  try {
    const example = await import('./examples/rendering/jelly-slider/index.ts');
    buildControls(example.controls as Record<string, AnyControl | false>);
  } catch (err) {
    showError(err);
    throw err;
  }
}
