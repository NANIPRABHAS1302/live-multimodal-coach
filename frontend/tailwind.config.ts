import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        obsidian: {
          950: "#050507",
          900: "#0a0a0e",
          850: "#101016",
          800: "#171720",
          700: "#242430",
        },
        crimson: {
          500: "#ef4444",
          600: "#dc2626",
          700: "#b91c1c",
          900: "#450a0a",
        },
      },
      boxShadow: {
        crimson: "0 0 24px -4px rgba(220, 38, 38, 0.35)",
      },
    },
  },
  plugins: [],
};

export default config;
