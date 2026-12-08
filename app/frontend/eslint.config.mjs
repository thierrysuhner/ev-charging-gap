import { defineConfig, globalIgnores } from "eslint/config";
import nextVitals from "eslint-config-next/core-web-vitals";
import nextTs from "eslint-config-next/typescript";

const eslintConfig = defineConfig([
  ...nextVitals,
  ...nextTs,
  // Override default ignores of eslint-config-next.
  globalIgnores([
    // Default ignores of eslint-config-next:
    ".next/**",
    "out/**",
    "build/**",
    "next-env.d.ts",
    // MapLibre worker copied from node_modules (postinstall)
    "public/vendor/**",
    // Liquid Glass UI, installed with the shadcn CLI (see components.json); our few edits are listed in
    // docs/app.md, design
    "components/liquid-glass/**",
  ]),
]);

export default eslintConfig;
