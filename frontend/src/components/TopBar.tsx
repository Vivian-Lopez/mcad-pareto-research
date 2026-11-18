import React from "react";
import { AppBar, Toolbar, Typography, Chip, Box, IconButton } from "@mui/material";
import MenuIcon from "@mui/icons-material/Menu";
import { IS_DEMO } from "../config";
import { DRAWER_WIDTH } from "./Sidebar";

interface Props {
    title: string;
    backendStatus: "unknown" | "online" | "offline";
    onMenu: () => void;
}

export default function TopBar({ title, backendStatus, onMenu }: Props) {
    const statusColor =
        backendStatus === "online"
            ? "success"
            : backendStatus === "offline"
                ? "error"
                : "default";

    const statusLabel =
        backendStatus === "online"
            ? "API Online"
            : backendStatus === "offline"
                ? "API Offline"
                : "Checking…";

    return (
        <AppBar
            position="fixed"
            elevation={0}
            sx={{
                width: { xs: "100%", md: `calc(100% - ${DRAWER_WIDTH}px)` },
                ml: { xs: 0, md: `${DRAWER_WIDTH}px` },
                bgcolor: "background.paper",
                borderBottom: "1px solid",
                borderColor: "divider",
                color: "text.primary",
            }}
        >
            <Toolbar>
                <IconButton onClick={onMenu} aria-label="Open navigation" edge="start" sx={{ display: { md: "none" }, mr: 1 }}><MenuIcon /></IconButton>
                <Typography variant="h6" fontWeight={600} sx={{ flexGrow: 1, fontSize: { xs: "1rem", sm: "1.25rem" } }}>
                    {title}
                </Typography>
                <Box>
                    <Chip label={IS_DEMO ? "Recorded demo" : statusLabel} color={IS_DEMO ? "primary" : statusColor} size="small" variant={IS_DEMO ? "outlined" : "filled"} />
                </Box>
            </Toolbar>
        </AppBar>
    );
}
