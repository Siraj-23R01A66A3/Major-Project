import React, { useState } from 'react';
import { Layout } from './components/layout/Layout';
import { Overview } from './pages/Overview';
import { DatasetManagement } from './pages/DatasetManagement';
import { DataCleaning } from './pages/DataCleaning';
import { DataVisualization } from './pages/DataVisualization';
import { ModelTraining } from './pages/ModelTraining';
import { Experiments } from './pages/Experiments';
import { ModelEvaluation } from './pages/ModelEvaluation';
import { TextPrediction } from './pages/TextPrediction';
import { Reports } from './pages/Reports';
import { SettingsPage } from './pages/SettingsPage';

const PAGE_METADATA: Record<string, { title: string; subtitle: string }> = {
  overview: {
    title: 'Research Project Overview',
    subtitle: 'Parameter-Efficient Transfer Learning for Text Intelligence — Adapting Foundation Models with Minimal Data',
  },
  datasets: {
    title: 'Dataset Management & Inspection',
    subtitle: 'Upload, inspect schema, and configure NLP text and target classification columns',
  },
  cleaning: {
    title: '8-Step NLP Data Cleaning Pipeline',
    subtitle: 'Reference Image 1: Missing values, deduplication, text normalization, and categorical encoding',
  },
  visualizations: {
    title: 'Interactive Data Visualizations',
    subtitle: 'Reference Image 1: Class distributions, length histograms, duplicates, and salient n-grams',
  },
  training: {
    title: 'Foundation Model Fine-Tuning',
    subtitle: 'Reference Image 2: Stratified splitting & parameter-efficient adaptation (LoRA / Head / Full)',
  },
  experiments: {
    title: 'Academic Experiments Benchmarking',
    subtitle: 'Cross-method comparative analysis, parameter efficiency trade-offs, and training curves',
  },
  evaluation: {
    title: 'Held-Out Test Set Evaluation',
    subtitle: 'Reference Image 2: Unbiased test metrics, confusion matrix heatmap, and error analysis',
  },
  predictions: {
    title: 'Real-Time Text Intelligence Inference',
    subtitle: 'Test trained adapter weights on arbitrary user sentences or batch text inputs',
  },
  reports: {
    title: 'Academic Reports & Exports',
    subtitle: 'Download complete Markdown thesis reports, cleaned datasets, and evaluation artifacts',
  },
  settings: {
    title: 'Hardware & System Telemetry',
    subtitle: 'NVIDIA CUDA acceleration, PyTorch/Transformers dependencies, and model specifications',
  },
};

interface ErrorBoundaryProps {
  children: React.ReactNode;
}
interface ErrorBoundaryState {
  hasError: boolean;
  error: Error | null;
}

class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error: Error) {
    return { hasError: true, error };
  }

  componentDidCatch(error: Error, errorInfo: React.ErrorInfo) {
    console.error("ErrorBoundary caught:", error, errorInfo);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-slate-50 flex items-center justify-center p-6">
          <div className="bg-white border border-rose-200 rounded-xl p-8 max-w-lg shadow-sm text-center">
            <div className="w-12 h-12 bg-rose-50 text-rose-600 rounded-xl flex items-center justify-center mx-auto mb-4 font-bold text-xl">
              !
            </div>
            <h3 className="text-base font-bold text-slate-900">Application Rendering Notice</h3>
            <p className="text-xs text-slate-500 mt-2 leading-relaxed">
              {this.state.error?.message || "An unexpected render issue occurred."}
            </p>
            <button
              onClick={() => {
                this.setState({ hasError: false, error: null });
                window.location.reload();
              }}
              className="mt-5 bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold px-4 py-2 rounded-lg transition-colors"
            >
              Reload Interface
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

export const App: React.FC = () => {
  const [currentPage, setCurrentPage] = useState<string>('overview');
  const [selectedExperimentId, setSelectedExperimentId] = useState<string | undefined>(undefined);

  const handleNavigate = (page: string) => {
    setCurrentPage(page);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleSelectExperiment = (expId: string) => {
    setSelectedExperimentId(expId);
  };

  const currentMeta = PAGE_METADATA[currentPage] || PAGE_METADATA.overview;

  return (
    <ErrorBoundary>
      <Layout
        currentPage={currentPage}
        onNavigate={handleNavigate}
        title={currentMeta.title}
        subtitle={currentMeta.subtitle}
      >
        {currentPage === 'overview' && <Overview onNavigate={handleNavigate} />}
        {currentPage === 'datasets' && <DatasetManagement onNavigate={handleNavigate} />}
        {currentPage === 'cleaning' && <DataCleaning onNavigate={handleNavigate} />}
        {currentPage === 'visualizations' && <DataVisualization onNavigate={handleNavigate} />}
        {currentPage === 'training' && <ModelTraining onNavigate={handleNavigate} />}
        {currentPage === 'experiments' && (
          <Experiments onNavigate={handleNavigate} onSelectExperiment={handleSelectExperiment} />
        )}
        {currentPage === 'evaluation' && (
          <ModelEvaluation onNavigate={handleNavigate} selectedExpId={selectedExperimentId} />
        )}
        {currentPage === 'predictions' && <TextPrediction onNavigate={handleNavigate} />}
        {currentPage === 'reports' && <Reports onNavigate={handleNavigate} />}
        {currentPage === 'settings' && <SettingsPage />}
      </Layout>
    </ErrorBoundary>
  );
};

export default App;
