import React, { useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts';
import { RefreshCw, Plus, ExternalLink, Search, Check, Sparkles, X } from 'lucide-react';

export interface ModelDatasetItem {
  id: string;
  name: string;
  cuisine: string;
  category: string;
  source: 'TheMealDB' | 'Unsplash' | 'User Upload' | 'Web URL';
  sourceUrl: string;
  localPath: string;
  labels: string[];
  sensory: [number, number, number, number, number, number];
}

export interface TrainedModelSummary {
  version: string;
  architecture: string;
  optimizer: string;
  lossFunction: string;
  trainedAt: string;
  trainingDurationMs: number;
  epochs: number;
  learningRate: number;
  featureDimension: number;
  labelCount: number;
  datasetSize: number;
  trainSplitSize: number;
  valSplitSize: number;
  metrics: {
    trainLossFinal: number;
    valLossFinal: number;
    valMacroF1: number;
    valMicroF1: number;
    valMAP: number;
    valPrecision: number;
    valRecall: number;
    sensoryMae: number;
    perAxis: {
      axis: string;
      labelCount: number;
      f1: number;
      precision: number;
      recall: number;
      accuracy: number;
    }[];
  };
  lossHistory: {
    epoch: number;
    trainLoss: number;
    valLoss: number;
    valMacroF1: number;
  }[];
  taxonomy: {
    id: string;
    axis: string;
    name: string;
  }[];
  dataset: ModelDatasetItem[];
}

interface TrainedModelPanelProps {
  model: TrainedModelSummary | null;
  isLoading: boolean;
  isTraining: boolean;
  onRetrain: (epochs: number) => Promise<void>;
  onSelectTrainingDish: (item: ModelDatasetItem) => void;
  onModelUpdated: (updated: TrainedModelSummary) => void;
}

const AXIS_LABELS: Record<string, string> = {
  cooking: 'Cooking',
  texture: 'Texture',
  dietary: 'Dietary',
  cuisine: 'Cuisine',
  flavor: 'Flavor',
  nutrition: 'Nutrition',
};

export const TrainedModelPanel: React.FC<TrainedModelPanelProps> = ({
  model,
  isLoading,
  isTraining,
  onRetrain,
  onSelectTrainingDish,
  onModelUpdated,
}) => {
  const [selectedEpochs, setSelectedEpochs] = useState<number>(120);
  const [sourceFilter, setSourceFilter] = useState<'ALL' | 'TheMealDB' | 'Unsplash' | 'Custom'>('ALL');
  const [searchQuery, setSearchQuery] = useState('');
  const [showAddForm, setShowAddForm] = useState(false);

  // Add training sample form state
  const [newName, setNewName] = useState('');
  const [newCuisine, setNewCuisine] = useState('');
  const [newImageUrl, setNewImageUrl] = useState('');
  const [newImageBase64, setNewImageBase64] = useState('');
  const [selectedLabelIds, setSelectedLabelIds] = useState<string[]>([]);
  const [isSubmittingSample, setIsSubmittingSample] = useState(false);
  const [formMessage, setFormMessage] = useState<{ type: 'error' | 'success'; text: string } | null>(null);

  if (isLoading && !model) {
    return (
      <div className="bg-white border border-[#E5E0D8] rounded-2xl p-6 shadow-[0_4px_24px_rgb(0,0,0,0.03)]">
        <div className="text-sm font-mono text-stone-600">Loading trained multi-scale model metadata...</div>
      </div>
    );
  }

  if (!model) return null;

  const filteredDataset = model.dataset.filter((item) => {
    const matchesSource =
      sourceFilter === 'ALL'
        ? true
        : sourceFilter === 'Custom'
          ? item.source === 'User Upload' || item.source === 'Web URL'
          : item.source === sourceFilter;
    const q = searchQuery.trim().toLowerCase();
    const matchesSearch =
      !q ||
      item.name.toLowerCase().includes(q) ||
      item.cuisine.toLowerCase().includes(q) ||
      item.category.toLowerCase().includes(q);
    return matchesSource && matchesSearch;
  });

  const axisChartData = model.metrics.perAxis.map((a) => ({
    axis: AXIS_LABELS[a.axis] || a.axis,
    f1Pct: Math.round(a.f1 * 100),
    accPct: Math.round(a.accuracy * 100),
    precPct: Math.round(a.precision * 100),
  }));

  const toggleLabel = (id: string) => {
    setSelectedLabelIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const handleSampleFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      const dataUrl = ev.target?.result;
      if (typeof dataUrl === 'string') {
        setNewImageBase64(dataUrl);
        setNewImageUrl('');
      }
    };
    reader.readAsDataURL(file);
  };

  const handleAddSample = async (e: React.FormEvent) => {
    e.preventDefault();
    setFormMessage(null);
    if (!newName.trim()) {
      setFormMessage({ type: 'error', text: 'Enter a dish name.' });
      return;
    }
    if (!newImageUrl.trim() && !newImageBase64) {
      setFormMessage({ type: 'error', text: 'Provide a public food image URL or upload a JPEG/PNG file.' });
      return;
    }
    if (selectedLabelIds.length === 0) {
      setFormMessage({ type: 'error', text: 'Select at least one attribute label.' });
      return;
    }

    setIsSubmittingSample(true);
    try {
      const res = await fetch('/api/model/add-training-sample', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: newName.trim(),
          cuisine: newCuisine.trim() || 'International',
          imageUrl: newImageUrl.trim() || undefined,
          imageBase64: !newImageUrl.trim() ? newImageBase64 : undefined,
          labels: selectedLabelIds,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.details || data.error || 'Could not add training image');
      }
      onModelUpdated(data.model);
      setNewName('');
      setNewCuisine('');
      setNewImageUrl('');
      setNewImageBase64('');
      setSelectedLabelIds([]);
      setFormMessage({
        type: 'success',
        text: `Added "${data.addedSample.name}" and retrained on ${data.model.datasetSize} food images.`,
      });
    } catch (err: any) {
      setFormMessage({ type: 'error', text: err.message || 'Training update failed.' });
    } finally {
      setIsSubmittingSample(false);
    }
  };

  return (
    <section className="bg-white border border-[#E5E0D8] rounded-2xl p-6 sm:p-8 space-y-6 shadow-[0_4px_24px_rgb(0,0,0,0.03)]">
      {/* Header Row */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-[#E8E4DC] pb-5">
        <div className="space-y-1">
          <h2 className="text-xl sm:text-2xl font-bold text-stone-900 font-heading">
            Trained Model & Internet Food Corpus
          </h2>
          <p className="text-xs sm:text-sm text-stone-600 max-w-3xl">
            Multi-scale convolutional feature extractor ({model.featureDimension} pixel-level features: 3×3 edges, 7×7 local variance & HSV clusters, 15×15+ global geometry) trained with Asymmetric Loss across {model.datasetSize} real food photographs sourced from TheMealDB & Unsplash.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <select
            value={selectedEpochs}
            onChange={(e) => setSelectedEpochs(Number(e.target.value))}
            disabled={isTraining}
            className="px-3 py-2 rounded-xl border border-[#DDD7CD] bg-[#FAF8F5] text-stone-900 text-xs sm:text-sm font-mono font-semibold cursor-pointer"
            aria-label="Training epochs"
          >
            <option value={80}>80 Epochs</option>
            <option value={120}>120 Epochs</option>
            <option value={200}>200 Epochs</option>
          </select>

          <button
            onClick={() => setShowAddForm((prev) => !prev)}
            className="px-3.5 py-2 rounded-xl border border-[#DDD7CD] bg-[#FAF8F5] hover:bg-[#EFECE6] text-stone-900 text-xs sm:text-sm font-semibold flex items-center gap-1.5 cursor-pointer transition-colors"
          >
            {showAddForm ? <X className="w-4 h-4" /> : <Plus className="w-4 h-4" />}
            <span>{showAddForm ? 'Close Form' : 'Add Food Image'}</span>
          </button>

          <button
            onClick={() => onRetrain(selectedEpochs)}
            disabled={isTraining}
            className="px-4 py-2 rounded-xl bg-stone-900 hover:bg-stone-800 text-white text-xs sm:text-sm font-semibold flex items-center gap-2 cursor-pointer transition-colors disabled:opacity-50"
          >
            <RefreshCw className={`w-4 h-4 text-amber-300 ${isTraining ? 'animate-spin' : ''}`} />
            <span>{isTraining ? 'Training...' : 'Retrain Model'}</span>
          </button>
        </div>
      </div>

      {/* Add New Training Food Image Form */}
      {showAddForm && (
        <form
          onSubmit={handleAddSample}
          className="p-5 rounded-xl bg-[#FAF8F5] border border-[#E5E0D8] space-y-4"
        >
          <div className="flex items-center justify-between">
            <h3 className="font-heading font-bold text-base text-stone-900">
              Add Labeled Food Image & Retrain
            </h3>
            <span className="text-xs font-mono text-stone-500">
              JPEG/PNG · Public HTTPS URL or local file
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <input
              type="text"
              placeholder="Dish name (e.g., Beef Tacos)"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              className="px-3 py-2 rounded-lg border border-[#DDD7CD] bg-white text-sm text-stone-900 focus:outline-none focus:ring-2 focus:ring-stone-900/20"
            />
            <input
              type="text"
              placeholder="Cuisine (e.g., Mexican)"
              value={newCuisine}
              onChange={(e) => setNewCuisine(e.target.value)}
              className="px-3 py-2 rounded-lg border border-[#DDD7CD] bg-white text-sm text-stone-900 focus:outline-none focus:ring-2 focus:ring-stone-900/20"
            />
            <input
              type="url"
              placeholder="Public image URL (optional if uploading)"
              value={newImageUrl}
              onChange={(e) => {
                setNewImageUrl(e.target.value);
                if (e.target.value) setNewImageBase64('');
              }}
              className="px-3 py-2 rounded-lg border border-[#DDD7CD] bg-white text-sm text-stone-900 focus:outline-none focus:ring-2 focus:ring-stone-900/20"
            />
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs">
            <label className="px-3 py-1.5 rounded-lg border border-[#DDD7CD] bg-white hover:bg-[#EFECE6] text-stone-800 font-semibold cursor-pointer">
              {newImageBase64 ? 'Image Selected (Replace)' : 'Or Upload Local JPEG/PNG'}
              <input type="file" accept="image/jpeg,image/png" onChange={handleSampleFile} className="hidden" />
            </label>
            {newImageBase64 && (
              <span className="text-stone-700 font-mono">Local image ready for training.</span>
            )}
          </div>

          <div className="space-y-2">
            <div className="text-xs font-mono font-semibold text-stone-700">
              Select Ground-Truth Attributes ({selectedLabelIds.length} selected):
            </div>
            <div className="flex flex-wrap gap-1.5 max-h-36 overflow-y-auto pr-1">
              {model.taxonomy.map((lbl) => {
                const active = selectedLabelIds.includes(lbl.id);
                return (
                  <button
                    key={lbl.id}
                    type="button"
                    onClick={() => toggleLabel(lbl.id)}
                    className={`px-2.5 py-1 rounded-md text-xs font-mono border cursor-pointer transition-colors flex items-center gap-1 ${
                      active
                        ? 'bg-stone-900 text-white border-stone-900 font-semibold'
                        : 'bg-white text-stone-700 border-[#DDD7CD] hover:border-stone-500'
                    }`}
                  >
                    {active && <Check className="w-3 h-3" />}
                    <span>{lbl.name}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {formMessage && (
            <div
              className={`text-xs font-mono px-3 py-2 rounded-lg border ${
                formMessage.type === 'error'
                  ? 'bg-rose-50 border-rose-200 text-rose-800'
                  : 'bg-emerald-50 border-emerald-200 text-emerald-800'
              }`}
            >
              {formMessage.text}
            </div>
          )}

          <div className="flex justify-end">
            <button
              type="submit"
              disabled={isSubmittingSample}
              className="px-4 py-2 rounded-xl bg-stone-900 hover:bg-stone-800 text-white text-xs sm:text-sm font-semibold cursor-pointer disabled:opacity-50"
            >
              {isSubmittingSample ? 'Adding & Retraining...' : 'Save Image & Retrain Model'}
            </button>
          </div>
        </form>
      )}

      {/* Key Out-of-Sample Evaluation KPIs */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
        {[
          { label: 'Training Images', value: `${model.datasetSize}`, sub: `${model.trainSplitSize} train / ${model.valSplitSize} val` },
          { label: 'Validation mAP', value: `${(model.metrics.valMAP * 100).toFixed(1)}%`, sub: 'Held-out 20% split' },
          { label: 'Micro-F1 Score', value: `${(model.metrics.valMicroF1 * 100).toFixed(1)}%`, sub: 'Threshold τ = 0.50' },
          { label: 'Precision / Recall', value: `${Math.round(model.metrics.valPrecision * 100)}% / ${Math.round(model.metrics.valRecall * 100)}%`, sub: 'Balanced ASL' },
          { label: 'Sensory MAE', value: `${model.metrics.sensoryMae.toFixed(1)}`, sub: '0–100 radar scale' },
          { label: 'Fit Time', value: `${(model.trainingDurationMs / 1000).toFixed(2)}s`, sub: `${model.epochs} epochs` },
        ].map((kpi) => (
          <div
            key={kpi.label}
            className="p-3.5 rounded-xl bg-[#FAF8F5] border border-[#E8E4DC] space-y-1"
          >
            <div className="text-[11px] font-mono uppercase tracking-wider text-stone-500 font-semibold">
              {kpi.label}
            </div>
            <div className="text-xl font-bold text-stone-900 font-mono tabular-nums">
              {kpi.value}
            </div>
            <div className="text-[11px] text-stone-600 font-mono truncate">
              {kpi.sub}
            </div>
          </div>
        ))}
      </div>

      {/* Real Training Curves (Recharts) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="p-4 sm:p-5 rounded-xl bg-[#FAF8F5] border border-[#E8E4DC] space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="font-heading font-bold text-base text-stone-900">
              Asymmetric Loss (ASL) Convergence
            </h3>
            <span className="text-xs font-mono text-stone-500">
              Final Train: {model.metrics.trainLossFinal.toFixed(3)} · Val: {model.metrics.valLossFinal.toFixed(3)}
            </span>
          </div>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={model.lossHistory} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E5E0D8" />
                <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: '#57534e' }} />
                <YAxis tick={{ fontSize: 11, fill: '#57534e' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#FFFFFF',
                    borderColor: '#E5E0D8',
                    borderRadius: '10px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Line type="monotone" dataKey="trainLoss" name="Train ASL Loss" stroke="#1c1917" strokeWidth={2.5} dot={{ r: 2.5 }} />
                <Line type="monotone" dataKey="valLoss" name="Validation ASL Loss" stroke="#d97706" strokeWidth={2.5} dot={{ r: 2.5 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="p-4 sm:p-5 rounded-xl bg-[#FAF8F5] border border-[#E8E4DC] space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="font-heading font-bold text-base text-stone-900">
              Validation Performance by Attribute Axis
            </h3>
            <span className="text-xs font-mono text-stone-500">
              {model.labelCount} multi-label outputs
            </span>
          </div>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={axisChartData} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E5E0D8" />
                <XAxis dataKey="axis" tick={{ fontSize: 11, fill: '#57534e' }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: '#57534e' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#FFFFFF',
                    borderColor: '#E5E0D8',
                    borderRadius: '10px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="f1Pct" name="F1 Score (%)" fill="#1c1917" radius={[4, 4, 0, 0]} />
                <Bar dataKey="accPct" name="Accuracy (%)" fill="#b45309" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Internet-Sourced Food Image Corpus Gallery */}
      <div className="space-y-4 pt-2 border-t border-[#E8E4DC]">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h3 className="font-heading font-bold text-lg text-stone-900">
              Training Image Corpus ({filteredDataset.length} of {model.datasetSize})
            </h3>
            <p className="text-xs text-stone-600">
              Click any trained food photograph to load it into the 2D Receptive Field Stage and run live inference.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-stone-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                placeholder="Search dish or cuisine..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="pl-8 pr-3 py-1.5 rounded-lg border border-[#DDD7CD] bg-[#FAF8F5] text-xs text-stone-900 focus:outline-none focus:ring-2 focus:ring-stone-900/20 w-44"
              />
            </div>
            <div className="flex items-center gap-1 p-1 bg-[#F5F2EB] rounded-lg border border-[#E8E4DC] text-xs font-mono">
              {(['ALL', 'TheMealDB', 'Unsplash', 'Custom'] as const).map((src) => (
                <button
                  key={src}
                  onClick={() => setSourceFilter(src)}
                  className={`px-2.5 py-1 rounded-md cursor-pointer transition-colors ${
                    sourceFilter === src
                      ? 'bg-white text-stone-900 font-bold shadow-2xs'
                      : 'text-stone-600 hover:text-stone-900'
                  }`}
                >
                  {src}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-3 max-h-96 overflow-y-auto pr-1">
          {filteredDataset.map((item) => (
            <div
              key={item.id}
              className="group rounded-xl border border-[#E5E0D8] bg-[#FAF8F5] hover:bg-white hover:border-stone-900 transition-all overflow-hidden flex flex-col"
            >
              <button
                onClick={() => onSelectTrainingDish(item)}
                className="text-left flex-1 flex flex-col cursor-pointer"
                title={`Inspect & classify ${item.name}`}
              >
                <div className="relative aspect-4/3 bg-stone-100 overflow-hidden w-full">
                  <img
                    src={item.localPath}
                    alt={item.name}
                    loading="lazy"
                    className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                  />
                  <div className="absolute inset-0 bg-stone-950/0 group-hover:bg-stone-950/30 transition-colors flex items-center justify-center">
                    <span className="opacity-0 group-hover:opacity-100 transition-opacity text-[11px] font-mono font-bold text-white bg-stone-900/90 px-2 py-1 rounded flex items-center gap-1">
                      <Sparkles className="w-3 h-3 text-amber-300" />
                      Classify
                    </span>
                  </div>
                </div>
                <div className="p-2.5 flex-1 flex flex-col justify-between gap-1">
                  <div className="text-xs font-bold text-stone-900 leading-snug line-clamp-2 font-heading">
                    {item.name}
                  </div>
                  <div className="text-[10px] font-mono text-stone-500 flex items-center justify-between gap-1">
                    <span className="truncate">{item.cuisine}</span>
                    <span className="text-stone-700 font-semibold shrink-0">{item.labels.length} tags</span>
                  </div>
                </div>
              </button>
              <div className="px-2.5 pb-2 flex items-center justify-between text-[10px] font-mono text-stone-400 border-t border-[#ECE7DE] pt-1.5">
                <span className="truncate">{item.source}</span>
                {item.sourceUrl.startsWith('http') && (
                  <a
                    href={item.sourceUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-stone-500 hover:text-stone-900"
                    title="View source"
                    onClick={(e) => e.stopPropagation()}
                  >
                    <ExternalLink className="w-3 h-3" />
                  </a>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
};
