import js from "@eslint/js";
import tseslint from "typescript-eslint";
import globals from "globals";

export default tseslint.config(
    { ignores: ["dist/**", "node_modules/**"] },
    js.configs.recommended,
    ...tseslint.configs.recommended,
    {
        files: ["src/**/*.{ts,tsx}"],
        languageOptions: { globals: globals.browser },
        rules: {
            // Existing components intentionally retain unused React imports and
            // callback arguments. TypeScript checks names and type compatibility.
            "@typescript-eslint/no-unused-vars": "off",
            "no-undef": "off",
        },
    },
);
