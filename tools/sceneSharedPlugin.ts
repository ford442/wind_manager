import { fileURLToPath } from 'node:url';
import { build, type Plugin } from 'vite';

const ENTRY = fileURLToPath(new URL('../src/render/sceneShared.ts', import.meta.url));
const FILE = 'scene-shared.js';

/** Bundle `src/render/sceneShared.ts` into one ES module, in memory. */
async function bundleSceneShared(): Promise<string> {
  const result = await build({
    configFile: false,
    logLevel: 'silent',
    build: {
      write: false,
      target: 'es2022',
      lib: { entry: ENTRY, formats: ['es'], fileName: () => FILE },
    },
  });
  const outputs = Array.isArray(result) ? result : [result];
  for (const out of outputs) {
    if (!('output' in out)) continue;
    const chunk = out.output.find((o) => o.type === 'chunk');
    if (chunk) return chunk.code;
  }
  throw new Error(`scene-shared: bundling ${ENTRY} produced no chunk`);
}

/**
 * The legacy art playground (`public/prototype.html`) imports `./scene-shared.js`,
 * a bundle of the TypeScript scene helpers it shares with the simulations.
 * It is a build output, so it is never committed: the dev server answers
 * `/scene-shared.js` with a fresh bundle, and `vite build` emits it into `dist/`.
 */
export function sceneShared(): Plugin {
  return {
    name: 'wind-manager:scene-shared',
    // Unit tests never load the playground.
    apply: (config) => config.mode !== 'test',
    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        const path = req.url?.split('?')[0] ?? '';
        if (path !== `/${FILE}` && !path.endsWith(`/${FILE}`)) {
          next();
          return;
        }
        try {
          const code = await bundleSceneShared();
          res.setHeader('Content-Type', 'text/javascript');
          res.setHeader('Cache-Control', 'no-cache');
          res.end(code);
        } catch (err) {
          next(err);
        }
      });
    },
    async generateBundle() {
      this.emitFile({ type: 'asset', fileName: FILE, source: await bundleSceneShared() });
    },
  };
}
