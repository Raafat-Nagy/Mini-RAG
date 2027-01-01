import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

export default defineConfig(({ mode }) => ({
  plugins: [react(), tailwindcss()],
  server: {
    // The browser sees one origin, so the API needs no CORS settings.
    proxy: { "/api": loadEnv(mode, import.meta.dirname, "API_URL").API_URL ?? "http://127.0.0.1:8000" },
  },
}));
