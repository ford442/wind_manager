import eslint from '@eslint/js';
import tsParser from '@typescript-eslint/parser';
import tsPlugin from '@typescript-eslint/eslint-plugin';
import globals from 'globals';

/** Rules shared by every TypeScript file (type-aware via tsconfig.json). */
const tsRules = {
  ...tsPlugin.configs.recommended.rules,
  // Project is fully strict in tsconfig; keep ESLint aligned with that intent.
  '@typescript-eslint/no-explicit-any': 'error',
  // Typed rules: a promise nobody handles loses its error, and a union member
  // without a case falls through silently.
  '@typescript-eslint/no-floating-promises': 'error',
  '@typescript-eslint/no-misused-promises': 'error',
  '@typescript-eslint/switch-exhaustiveness-check': 'error',
  '@typescript-eslint/no-unused-vars': [
    'error',
    { argsIgnorePattern: '^_', varsIgnorePattern: '^_' },
  ],
  '@typescript-eslint/consistent-type-imports': [
    'error',
    { prefer: 'type-imports', fixStyle: 'inline-type-imports' },
  ],
  // Typed-array indexing under noUncheckedIndexedAccess asserts in-range access with `!`.
  '@typescript-eslint/no-non-null-assertion': 'off',
  // TypeScript handles undefined identifiers; WebGPU types come from @webgpu/types.
  'no-undef': 'off',
};

/** @param {string[]} files @param {Record<string, boolean>} envGlobals */
const typescript = (files, envGlobals) => ({
  files,
  languageOptions: {
    ecmaVersion: 2022,
    sourceType: 'module',
    globals: envGlobals,
    parser: tsParser,
    parserOptions: {
      projectService: true,
      tsconfigRootDir: import.meta.dirname,
    },
  },
  plugins: { '@typescript-eslint': tsPlugin },
  rules: tsRules,
});

/** @type {import('eslint').Linter.Config[]} */
export default [
  {
    // `public/` holds hand-written static pages; `build/` is the CMake tree for ref/.
    ignores: ['dist/**', 'build/**', 'node_modules/**', 'public/**'],
  },
  eslint.configs.recommended,

  // The apps run in the browser.
  {
    ...typescript(['src/**/*.ts'], { ...globals.browser }),
    rules: {
      ...tsRules,
      // DOM lookups use typed helpers; occasional asserts on WebGPU canvas context are OK.
      'no-console': ['warn', { allow: ['error', 'warn'] }],
    },
  },

  // Tests and build tooling run in Node.
  typescript(['test/**/*.ts', 'tools/**/*.ts', 'vite.config.ts'], { ...globals.node }),

  // Plain-JS scripts: type-checked by tsc (// @ts-check), linted here. The
  // acceptance script also runs callbacks in the page, hence browser globals.
  {
    files: ['scripts/**/*.mjs', 'eslint.config.js'],
    languageOptions: {
      ecmaVersion: 2022,
      sourceType: 'module',
      globals: { ...globals.node, ...globals.browser },
    },
    rules: {
      'no-unused-vars': ['error', { argsIgnorePattern: '^_', varsIgnorePattern: '^_' }],
    },
  },
];
