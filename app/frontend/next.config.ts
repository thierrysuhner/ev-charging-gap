import type { NextConfig } from "next";

// Static export: the build in out/ is plain HTML/JS/CSS that FastAPI (or any web server) can serve.
const nextConfig: NextConfig = {
  output: "export",
  trailingSlash: true, // /site/ -> out/site/index.html, served by FastAPI StaticFiles
  images: { unoptimized: true },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
