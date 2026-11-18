import React, { lazy, Suspense, useEffect, useState, useCallback } from "react";
import { Alert, Box, CircularProgress, Toolbar, CssBaseline, useMediaQuery } from "@mui/material";
import { ThemeProvider, createTheme } from "@mui/material/styles";
import Sidebar, { DRAWER_WIDTH } from "./components/Sidebar";
import TopBar from "./components/TopBar";
import { IS_DEMO } from "./config";
const Content = IS_DEMO ? lazy(() => import("./pages/DemoPage")) : lazy(() => import("./pages/LivePage"));

const theme = createTheme({
    palette: {
        mode: "light",
        primary: { main: "#1565c0" },
        background: { default: "#f5f6fa", paper: "#ffffff" },
    },
    typography: {
        fontFamily: '"Inter", "Roboto", system-ui, sans-serif',
        body2: { fontSize: "0.875rem" },
        caption: { fontSize: "0.875rem" },
    },
    shape: { borderRadius: 8 },
    components: {
        MuiCard: {
            defaultProps: { elevation: 0 },
        },
    },
});

const PAGE_TITLES: Record<string, string> = {
    simulate: "Run Simulation",
    compare: "Engine Comparison",
    history: "Run History",
    summary: "Dashboard",
    analysis: "Analysis",
};

export default function App() {
    const readPage = () => {
        const route = window.location.hash.slice(1) || window.location.pathname.slice(1);
        return route in PAGE_TITLES ? route : IS_DEMO ? "summary" : "simulate";
    };
    const [page, setPage] = useState(readPage);
    const [mobileOpen, setMobileOpen] = useState(false);
    const mobile = useMediaQuery(theme.breakpoints.down("md"));
    const [backendStatus, setBackendStatus] = useState<"unknown" | "online" | "offline">("unknown");

    const handleBackendStatus = useCallback(
        (s: "online" | "offline") => setBackendStatus(s),
        []
    );

    useEffect(() => {
        const update = () => { setPage(readPage()); setMobileOpen(false); };
        window.addEventListener("hashchange", update);
        window.addEventListener("popstate", update);
        return () => { window.removeEventListener("hashchange", update); window.removeEventListener("popstate", update); };
    }, []);
    useEffect(() => { document.title = `${PAGE_TITLES[page]} · MC + AD Research`; }, [page]);

    function navigate(next: string) { window.location.hash = next; setMobileOpen(false); }

    return (
        <ThemeProvider theme={theme}>
            <CssBaseline />
            <Box sx={{ display: "flex" }}>
                <Sidebar currentPage={page} onNavigate={navigate} mobile={mobile} mobileOpen={mobileOpen} onClose={() => setMobileOpen(false)} />
                <TopBar title={IS_DEMO && page === "simulate" ? "Experiment explorer" : PAGE_TITLES[page] ?? ""} backendStatus={backendStatus} onMenu={() => setMobileOpen(true)} />
                <Box
                    component="main"
                    sx={{
                        flexGrow: 1,
                        p: { xs: 2, md: 3 },
                        width: { xs: "100%", md: `calc(100% - ${DRAWER_WIDTH}px)` },
                        minWidth: 0,
                        minHeight: "100vh",
                        bgcolor: "background.default",
                    }}
                >
                    <Toolbar />
                    {IS_DEMO && <Alert severity="info" sx={{ mb: 3 }}>Interactive demo · Historical measured results. Filters explore recorded experiments; no new benchmarks are executed.</Alert>}
                    <Suspense fallback={<CircularProgress aria-label="Loading page" />}><Content page={page} onBackendStatus={handleBackendStatus} /></Suspense>
                </Box>
            </Box>
        </ThemeProvider>
    );
}
