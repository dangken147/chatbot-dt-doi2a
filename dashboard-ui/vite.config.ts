import { defineConfig } from "vite";

export default defineConfig({
  base: "/static/dashboard-build/",
  build: {
    outDir: "../static/dashboard-build",
    emptyOutDir: true,
    rollupOptions: {
      input: "src/main.tsx",
      output: { entryFileNames: "dashboard.js", assetFileNames: "dashboard.[ext]" }
    }
  }
});
