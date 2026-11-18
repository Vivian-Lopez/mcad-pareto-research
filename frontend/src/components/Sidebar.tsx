import React from "react";
import {
    Drawer,
    List,
    ListItem,
    ListItemButton,
    ListItemIcon,
    ListItemText,
    Toolbar,
    Typography,
    Divider,
    Box,
} from "@mui/material";
import BarChartIcon from "@mui/icons-material/BarChart";
import PlayArrowIcon from "@mui/icons-material/PlayArrow";
import HistoryIcon from "@mui/icons-material/History";
import CompareArrowsIcon from "@mui/icons-material/CompareArrows";
import AnalyticsIcon from "@mui/icons-material/Analytics";
import { IS_DEMO } from "../config";

export const DRAWER_WIDTH = 240;

interface Props {
    currentPage: string;
    onNavigate: (page: string) => void;
    mobile: boolean;
    mobileOpen: boolean;
    onClose: () => void;
}

const NAV_ITEMS = [
    { id: "simulate", label: "Run Simulation", icon: <PlayArrowIcon /> },
    { id: "compare", label: "Compare", icon: <CompareArrowsIcon /> },
    { id: "history", label: "Run History", icon: <HistoryIcon /> },
    { id: "summary", label: "Dashboard", icon: <BarChartIcon /> },
    { id: "analysis", label: "Analysis", icon: <AnalyticsIcon /> },
];

export default function Sidebar({ currentPage, onNavigate, mobile, mobileOpen, onClose }: Props) {
    return (
        <Drawer
            variant={mobile ? "temporary" : "permanent"}
            open={!mobile || mobileOpen}
            onClose={onClose}
            sx={{
                width: mobile ? 0 : DRAWER_WIDTH,
                flexShrink: 0,
                "& .MuiDrawer-paper": {
                    width: DRAWER_WIDTH,
                    boxSizing: "border-box",
                    bgcolor: "background.paper",
                    borderRight: "1px solid",
                    borderColor: "divider",
                },
            }}
        >
            <Toolbar disableGutters sx={{ px: 2, py: 1.5 }}>
                <Box display="flex" alignItems="center" gap={1}>
                    <BarChartIcon color="primary" />
                    <Typography variant="subtitle1" fontWeight={700} noWrap>
                        MC Benchmark
                    </Typography>
                </Box>
            </Toolbar>
            <Divider />
            <List component="nav" aria-label="Main navigation">
                {(IS_DEMO ? [NAV_ITEMS[3], NAV_ITEMS[1], NAV_ITEMS[0], NAV_ITEMS[4], NAV_ITEMS[2]] : NAV_ITEMS).map((item) => (
                    <ListItem key={item.id} disablePadding>
                        <ListItemButton
                            component="a"
                            href={`#${item.id}`}
                            aria-current={currentPage === item.id ? "page" : undefined}
                            selected={currentPage === item.id}
                            onClick={(event) => { if (!event.ctrlKey && !event.metaKey && !event.shiftKey) { event.preventDefault(); onNavigate(item.id); } }}
                            sx={{
                                borderRadius: 1,
                                mx: 0.5,
                                my: 0.25,
                                "&.Mui-selected": {
                                    bgcolor: "primary.main",
                                    color: "primary.contrastText",
                                    "& .MuiListItemIcon-root": { color: "primary.contrastText" },
                                    "&:hover": { bgcolor: "primary.dark" },
                                },
                            }}
                        >
                            <ListItemIcon sx={{ minWidth: 36 }}>{item.icon}</ListItemIcon>
                            <ListItemText
                                primary={IS_DEMO && item.id === "simulate" ? "Explore experiments" : IS_DEMO && item.id === "summary" ? "Project overview" : item.label}
                                primaryTypographyProps={{ fontSize: 14 }}
                            />
                        </ListItemButton>
                    </ListItem>
                ))}
            </List>
        </Drawer>
    );
}
