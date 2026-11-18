// A plain `npm run build` is safe for static hosting; local dev keeps the API.
export const IS_DEMO = import.meta.env.VITE_DEMO_MODE === "true" ||
    (import.meta.env.PROD && import.meta.env.VITE_DEMO_MODE !== "false");
// Public upstream; the deployment checkout is private. Its thesis PDF matches.
export const REPOSITORY_URL = "https://github.com/Vivian-Lopez/Monte-Carlo-and-Automatic-Differentiation-Systematic-Benchmarking-Framework";
export const REPORT_URL = `${REPOSITORY_URL}/blob/main/Final_Year_Project_Report/main.pdf`;
