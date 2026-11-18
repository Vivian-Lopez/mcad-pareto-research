import SimulatePage from "./SimulatePage";
import ComparePage from "./ComparePage";
import HistoryPage from "./HistoryPage";
import SummaryPage from "./SummaryPage";
import AnalysisPage from "./AnalysisPage";

// This entire module is omitted from a recorded-demo production build.
export default function LivePage({ page, onBackendStatus }: {
    page: string; onBackendStatus: (status: "online" | "offline") => void;
}) {
    switch (page) {
        case "simulate": return <SimulatePage onBackendStatus={onBackendStatus} />;
        case "compare": return <ComparePage />;
        case "history": return <HistoryPage />;
        case "summary": return <SummaryPage />;
        case "analysis": return <AnalysisPage />;
        default: return null;
    }
}
