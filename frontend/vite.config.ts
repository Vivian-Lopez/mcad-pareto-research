import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => ({
    plugins: [react()],
    define: mode === "demo" ? { "import.meta.env.VITE_DEMO_MODE": JSON.stringify("true") } : {},
    server: {
        port: 5173,
        proxy: {
            "/api": {
                target: "http://localhost:5050",
                changeOrigin: true,
            },
        },
    },
}));
