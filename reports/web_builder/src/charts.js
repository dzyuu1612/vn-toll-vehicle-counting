import Chart from 'chart.js/auto';

const PALETTE = {
  iceCyan: '#38BDF8',
  indigo: '#818CF8',
  emerald: '#34D399',
  amber: '#FBBF24',
  softSky: '#7DD3FC',
  rose: '#FB7185',
  slate: '#94A3B8',
  grid: 'rgba(148, 163, 184, 0.12)',
  radarAngle: 'rgba(148, 163, 184, 0.18)',
  tooltipBg: 'rgba(9, 15, 30, 0.96)',
  tooltipBorder: 'rgba(125, 211, 252, 0.38)',
  text: '#F8FAFC',
  muted: '#CBD5E1',
  pointCore: '#070E20'
};

const FONT_FAMILY = '"Plus Jakarta Sans", "Bricolage Grotesque", system-ui, sans-serif';
const MONO_FAMILY = '"JetBrains Mono", ui-monospace, monospace';

const SOURCE_LABELS_VI = {
  kaggle_road_vehicles: 'Ảnh đường bộ (Kaggle)',
  hf_ua_detrac: 'Camera đô thị (UA-DETRAC)',
  hf_truck_movement: 'Xe tải & vận tải',
  hf_road_traffic: 'Giao thông hỗn hợp',
  hf_trucks_yolov8: 'Xe tải chuyên biệt',
  visdrone: 'Ảnh Drone (giới hạn 8,3%)',
  hf_highway_tr: 'Đường cao tốc'
};

const CLASS_LABELS_VI = {
  car: 'Ô tô',
  bus: 'Xe buýt',
  motorbike: 'Xe máy',
  truck: 'Xe tải',
  container_trailer: 'Container 16m',
  bicycle: 'Xe đạp'
};

const STRATA_LABELS_VI = {
  rain_reflection: 'Mưa phản quang',
  day_clear: 'Ban ngày rõ nét',
  peak_congestion: 'Kẹt xe cao điểm',
  night_glare: 'Ban đêm chói đèn',
  high_speed: 'Cao tốc'
};

const DEFAULT_FACTS = {
  dataset: {
    total_images: 8401,
    source_image_counts: {
      kaggle_road_vehicles: 3003,
      hf_ua_detrac: 1800,
      hf_truck_movement: 1000,
      hf_road_traffic: 814,
      hf_trucks_yolov8: 707,
      visdrone: 700,
      hf_highway_tr: 377
    },
    per_split_class_boxes: {
      train: { car: 27917, bus: 12201, motorbike: 7357, truck: 4174, container_trailer: 2239, bicycle: 1753 },
      val: { car: 4809, bus: 3668, motorbike: 1845, truck: 674, container_trailer: 513, bicycle: 331 },
      test: { car: 5517, bus: 4225, motorbike: 1529, truck: 642, container_trailer: 526, bicycle: 486 }
    },
    stratum_image_counts: {
      rain_reflection: 2757,
      day_clear: 2507,
      peak_congestion: 1703,
      night_glare: 1177,
      high_speed: 257
    },
    golden_tier_a_strata: {
      day_clear: 36,
      night_glare: 36,
      rain_reflection: 36,
      peak_congestion: 36,
      high_speed: 36
    },
    phase_progression: [
      { phase: 'Giai đoạn 1 (v1.1)', total_images: 3442 },
      { phase: 'Giai đoạn 2 (v1.2)', total_images: 5398 },
      { phase: 'Giai đoạn 3 (v1.3)', total_images: 8401 }
    ]
  },
  models: [
    {
      model_key: 'rt_detr_v2',
      display_name: 'RT-DETRv2',
      golden_map50: 0.527775,
      phase1_baseline: { golden_map50: 0.489615 },
      phase2_baseline: { golden_map50: 0.471932 },
      per_class_ap50: { container_trailer: 0.99793, bus: 0.71767, car: 0.684984, truck: 0.395364, motorbike: 0.260722, bicycle: 0.109983 },
      per_stratum_f1: { day_clear: 0.415776, high_speed: 0.763514, night_glare: 0.510176, rain_reflection: 0.456722, peak_congestion: 0.410456 }
    },
    {
      model_key: 'rf_detr',
      display_name: 'RF-DETR',
      golden_map50: 0.482862,
      phase1_baseline: { golden_map50: 0.400784 },
      phase2_baseline: { golden_map50: 0.417157 },
      per_class_ap50: { container_trailer: 0.952898, bus: 0.646477, car: 0.640582, truck: 0.353636, motorbike: 0.219407, bicycle: 0.084175 },
      per_stratum_f1: { day_clear: 0.57265, high_speed: 0.777385, night_glare: 0.677104, rain_reflection: 0.667665, peak_congestion: 0.511084 }
    },
    {
      model_key: 'yolo26',
      display_name: 'YOLO26',
      golden_map50: 0.467766,
      phase1_baseline: { golden_map50: 0.442879 },
      phase2_baseline: { golden_map50: 0.39939 },
      per_class_ap50: { container_trailer: 0.995984, bus: 0.659118, car: 0.558561, truck: 0.350884, motorbike: 0.180159, bicycle: 0.061891 },
      per_stratum_f1: { day_clear: 0.604824, high_speed: 0.831373, night_glare: 0.691244, rain_reflection: 0.667917, peak_congestion: 0.502821 }
    },
    {
      model_key: 'd_fine',
      display_name: 'D-FINE',
      golden_map50: 0.412259,
      phase1_baseline: { golden_map50: 0.3491 },
      phase2_baseline: { golden_map50: 0.359217 },
      per_class_ap50: { container_trailer: 0.925147, bus: 0.602309, car: 0.48266, truck: 0.302083, motorbike: 0.114188, bicycle: 0.047168 },
      per_stratum_f1: { day_clear: 0.319084, high_speed: 0.618384, night_glare: 0.460472, rain_reflection: 0.355519, peak_congestion: 0.310254 }
    }
  ]
};

function toPct(val) {
  const num = Number(val || 0);
  return num <= 1.0 ? Number((num * 100).toFixed(2)) : Number(num.toFixed(2));
}

function getModelColor(key) {
  const k = String(key || '').toLowerCase();
  if (k.includes('rt_detr') || k.includes('rt-detr')) return PALETTE.iceCyan;
  if (k.includes('rf_detr') || k.includes('rf-detr')) return PALETTE.indigo;
  if (k.includes('d_fine') || k.includes('d-fine')) return PALETTE.emerald;
  if (k.includes('yolo')) return PALETTE.amber;
  return PALETTE.softSky;
}

function makeVerticalGradient(topColor, bottomColor) {
  return (context) => {
    const chart = context.chart;
    const area = chart && chart.chartArea;
    if (!area) return topColor;
    const grad = chart.ctx.createLinearGradient(0, area.top, 0, area.bottom);
    grad.addColorStop(0, topColor);
    grad.addColorStop(1, bottomColor);
    return grad;
  };
}

function makeHorizontalGradient(leftColor, rightColor) {
  return (context) => {
    const chart = context.chart;
    const area = chart && chart.chartArea;
    if (!area) return rightColor;
    const grad = chart.ctx.createLinearGradient(area.left, 0, area.right, 0);
    grad.addColorStop(0, leftColor);
    grad.addColorStop(1, rightColor);
    return grad;
  };
}

function formatSourceLabel(key, count, totalImgs) {
  if (key === 'visdrone') {
    const ratioStr = ((count / Math.max(totalImgs, 1)) * 100).toFixed(1).replace('.', ',');
    return `Ảnh Drone (giới hạn ${ratioStr}%)`;
  }
  return SOURCE_LABELS_VI[key] || key;
}

function formatPhaseLabel(rawPhase, idx) {
  const fallback = ['Giai đoạn 1 (v1.1)', 'Giai đoạn 2 (v1.2)', 'Giai đoạn 3 (v1.3)'];
  if (idx >= 0 && idx < fallback.length) {
    return fallback[idx];
  }
  return String(rawPhase || `Giai đoạn ${idx + 1}`);
}

function baseTooltip() {
  return {
    backgroundColor: PALETTE.tooltipBg,
    titleColor: '#FFFFFF',
    bodyColor: PALETTE.muted,
    borderColor: PALETTE.tooltipBorder,
    borderWidth: 1,
    padding: 11,
    cornerRadius: 10,
    displayColors: true,
    titleFont: { family: FONT_FAMILY, size: 12, weight: '700' },
    bodyFont: { family: MONO_FAMILY, size: 11 }
  };
}

function baseLegend() {
  return {
    labels: {
      color: PALETTE.text,
      font: { family: FONT_FAMILY, size: 11.5, weight: '600' },
      boxWidth: 11,
      boxHeight: 11,
      usePointStyle: true,
      pointStyle: 'rectRounded',
      padding: 12
    }
  };
}

function mountCanvas(id, config, registry) {
  if (typeof document === 'undefined') return null;
  const el = document.getElementById(id);
  if (!el) return null;
  const prev = Chart.getChart(el);
  if (prev) prev.destroy();
  const chart = new Chart(el, config);
  registry[id] = chart;
  return chart;
}

export function mountAnalyticsCharts(facts) {
  const data = facts && typeof facts === 'object' ? facts : DEFAULT_FACTS;
  const ds = data.dataset || DEFAULT_FACTS.dataset;
  const models = Array.isArray(data.models) && data.models.length > 0 ? data.models : DEFAULT_FACTS.models;

  const charts = {};

  // 1. #chartDataSources: Horizontal bar of all 7 real dataset sources
  const srcCounts = ds.source_image_counts || DEFAULT_FACTS.dataset.source_image_counts;
  const sortedSources = Object.entries(srcCounts).sort((a, b) => b[1] - a[1]);
  const totalImgs = ds.total_images || sortedSources.reduce((acc, [, v]) => acc + v, 0) || 8401;

  const srcKeys = sortedSources.map(([k]) => k);
  const srcLabels = sortedSources.map(([k, v]) => formatSourceLabel(k, v, totalImgs));
  const srcValues = sortedSources.map(([, v]) => v);
  const srcGradientBg = (context) => {
    const key = srcKeys[context.dataIndex];
    const chart = context.chart;
    const area = chart && chart.chartArea;
    let cStart = 'rgba(56, 189, 248, 0.35)';
    let cEnd = 'rgba(125, 211, 252, 0.85)';
    if (key === 'kaggle_road_vehicles') {
      cStart = 'rgba(129, 140, 248, 0.78)';
      cEnd = '#38BDF8';
    } else if (key === 'hf_ua_detrac') {
      cStart = 'rgba(56, 189, 248, 0.65)';
      cEnd = '#7DD3FC';
    } else if (key === 'visdrone') {
      cStart = 'rgba(245, 158, 11, 0.55)';
      cEnd = '#FBBF24';
    }
    if (!area) return cEnd;
    const grad = chart.ctx.createLinearGradient(area.left, 0, area.right, 0);
    grad.addColorStop(0, cStart);
    grad.addColorStop(1, cEnd);
    return grad;
  };
  const srcBorders = srcKeys.map((k) => {
    if (k === 'kaggle_road_vehicles') return 'rgba(125, 211, 252, 0.75)';
    if (k === 'visdrone') return 'rgba(251, 191, 36, 0.7)';
    return 'rgba(125, 211, 252, 0.42)';
  });

  mountCanvas(
    'chartDataSources',
    {
      type: 'bar',
      data: {
        labels: srcLabels,
        datasets: [
          {
            label: 'Số ảnh huấn luyện',
            data: srcValues,
            backgroundColor: srcGradientBg,
            borderColor: srcBorders,
            borderWidth: 1,
            borderRadius: 7,
            borderSkipped: false
          }
        ]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        layout: {
          padding: { left: 8, right: 10 }
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            ...baseTooltip(),
            callbacks: {
              label: (ctx) => {
                const v = ctx.parsed.x;
                const pct = ((v / totalImgs) * 100).toFixed(2);
                return ` ${v.toLocaleString('vi-VN')} ảnh (${pct}%)`;
              }
            }
          }
        },
        scales: {
          x: {
            grid: { color: PALETTE.grid },
            ticks: { color: PALETTE.muted, font: { family: MONO_FAMILY, size: 10.5 } }
          },
          y: {
            grid: { display: false },
            ticks: {
              color: PALETTE.text,
              font: { family: FONT_FAMILY, size: 11.5, weight: '600' },
              autoSkip: false
            }
          }
        }
      }
    },
    charts
  );

  // 2. #chartClassBalance: Stacked bar (Train / Val / Test) across all 6 VN-6 classes
  const splitBoxes = ds.per_split_class_boxes || DEFAULT_FACTS.dataset.per_split_class_boxes;
  const classOrder = ['car', 'bus', 'motorbike', 'truck', 'container_trailer', 'bicycle'];
  const classLabels = classOrder.map((c) => CLASS_LABELS_VI[c] || c);

  mountCanvas(
    'chartClassBalance',
    {
      type: 'bar',
      data: {
        labels: classLabels,
        datasets: [
          {
            label: 'Huấn luyện (70%)',
            data: classOrder.map((c) => (splitBoxes.train ? splitBoxes.train[c] || 0 : 0)),
            backgroundColor: makeVerticalGradient('#38BDF8', 'rgba(56, 189, 248, 0.48)'),
            borderColor: 'rgba(125, 211, 252, 0.55)',
            borderWidth: 1,
            borderRadius: 5
          },
          {
            label: 'Kiểm định (15%)',
            data: classOrder.map((c) => (splitBoxes.val ? splitBoxes.val[c] || 0 : 0)),
            backgroundColor: makeVerticalGradient('#34D399', 'rgba(52, 211, 153, 0.52)'),
            borderColor: 'rgba(110, 231, 183, 0.55)',
            borderWidth: 1,
            borderRadius: 5
          },
          {
            label: 'Kiểm thử (15%)',
            data: classOrder.map((c) => (splitBoxes.test ? splitBoxes.test[c] || 0 : 0)),
            backgroundColor: makeVerticalGradient('#FBBF24', 'rgba(251, 191, 36, 0.52)'),
            borderColor: 'rgba(253, 224, 71, 0.55)',
            borderWidth: 1,
            borderRadius: 5
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        layout: {
          padding: { left: 4, right: 6 }
        },
        plugins: {
          legend: baseLegend(),
          tooltip: {
            ...baseTooltip(),
            mode: 'index',
            intersect: false,
            callbacks: {
              label: (ctx) => ` ${ctx.dataset.label}: ${Number(ctx.parsed.y || 0).toLocaleString('vi-VN')} khung`
            }
          }
        },
        scales: {
          x: {
            stacked: true,
            grid: { display: false },
            ticks: {
              color: PALETTE.text,
              font: { family: FONT_FAMILY, size: 11, weight: '600' },
              autoSkip: false,
              maxRotation: 0
            }
          },
          y: {
            stacked: true,
            grid: { color: PALETTE.grid },
            ticks: { color: PALETTE.muted, font: { family: MONO_FAMILY, size: 10.5 } }
          }
        }
      }
    },
    charts
  );

  // 3. #chartStrata: 5 weather/density scenarios in 8,401 dataset (% share) vs balanced GOLDEN_REAL (20% each)
  const strataOrder = ['rain_reflection', 'day_clear', 'peak_congestion', 'night_glare', 'high_speed'];
  const strataLabels = strataOrder.map((k) => STRATA_LABELS_VI[k] || k);
  const strataCounts = ds.stratum_image_counts || DEFAULT_FACTS.dataset.stratum_image_counts;
  const goldenStrata = ds.golden_tier_a_strata || DEFAULT_FACTS.dataset.golden_tier_a_strata;
  const strataTotal = strataOrder.reduce((s, k) => s + (strataCounts[k] || 0), 0) || 8401;
  const goldenTotal = strataOrder.reduce((s, k) => s + (goldenStrata[k] || 36), 0) || 180;

  mountCanvas(
    'chartStrata',
    {
      type: 'bar',
      data: {
        labels: strataLabels,
        datasets: [
          {
            label: 'Tập dữ liệu 8.401 ảnh (% tỷ trọng)',
            data: strataOrder.map((k) => Number((((strataCounts[k] || 0) / strataTotal) * 100).toFixed(1))),
            backgroundColor: makeVerticalGradient('#818CF8', 'rgba(129, 140, 248, 0.42)'),
            borderColor: 'rgba(165, 180, 252, 0.65)',
            borderWidth: 1,
            borderRadius: 6
          },
          {
            label: 'Tập kiểm chuẩn 180 ảnh (20% mỗi nhóm)',
            data: strataOrder.map((k) => Number((((goldenStrata[k] || 36) / goldenTotal) * 100).toFixed(1))),
            backgroundColor: makeVerticalGradient('#34D399', 'rgba(52, 211, 153, 0.42)'),
            borderColor: 'rgba(110, 231, 183, 0.65)',
            borderWidth: 1,
            borderRadius: 6
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        layout: {
          padding: { left: 4, right: 6 }
        },
        plugins: {
          legend: baseLegend(),
          tooltip: {
            ...baseTooltip(),
            callbacks: {
              label: (ctx) => {
                const idx = ctx.dataIndex;
                const key = strataOrder[idx];
                const rawCount = ctx.datasetIndex === 0 ? strataCounts[key] || 0 : goldenStrata[key] || 36;
                return ` ${ctx.dataset.label}: ${ctx.parsed.y}% (${rawCount.toLocaleString('vi-VN')} ảnh)`;
              }
            }
          }
        },
        scales: {
          x: {
            grid: { display: false },
            ticks: {
              color: PALETTE.text,
              font: { family: FONT_FAMILY, size: 11, weight: '600' },
              autoSkip: false,
              maxRotation: 0
            }
          },
          y: {
            max: 40,
            grid: { color: PALETTE.grid },
            ticks: {
              color: PALETTE.muted,
              font: { family: MONO_FAMILY, size: 10.5 },
              callback: (v) => `${v}%`
            }
          }
        }
      }
    },
    charts
  );

  // 4. #chartPhaseGrowth: Combo chart Phase 1 -> Phase 2 -> Phase 3 dataset size vs GOLDEN mAP@50 (%)
  const phaseProg = Array.isArray(ds.phase_progression) && ds.phase_progression.length >= 3
    ? ds.phase_progression
    : DEFAULT_FACTS.dataset.phase_progression;
  const phaseLabels = phaseProg.map((p, idx) => formatPhaseLabel(p.phase, idx));
  const phaseImageCounts = phaseProg.map((p) => p.total_images);

  const modelLines = models.map((m) => {
    const col = getModelColor(m.model_key);
    const p1 = m.phase1_baseline ? toPct(m.phase1_baseline.golden_map50) : 40;
    const p2 = m.phase2_baseline ? toPct(m.phase2_baseline.golden_map50) : 42;
    const p3 = toPct(m.golden_map50);
    return {
      type: 'line',
      label: `${m.display_name} (%)`,
      data: [p1, p2, p3],
      borderColor: col,
      backgroundColor: col,
      borderWidth: 2.8,
      pointRadius: 4.8,
      pointHoverRadius: 7,
      pointBackgroundColor: PALETTE.pointCore,
      pointBorderColor: col,
      pointBorderWidth: 2.4,
      tension: 0.28,
      yAxisID: 'y'
    };
  });

  mountCanvas(
    'chartPhaseGrowth',
    {
      type: 'bar',
      data: {
        labels: phaseLabels,
        datasets: [
          {
            type: 'bar',
            label: 'Số ảnh huấn luyện',
            data: phaseImageCounts,
            backgroundColor: makeVerticalGradient('rgba(125, 211, 252, 0.3)', 'rgba(129, 140, 248, 0.1)'),
            borderColor: 'rgba(125, 211, 252, 0.45)',
            borderWidth: 1,
            borderRadius: 7,
            yAxisID: 'y1',
            barPercentage: 0.46
          },
          ...modelLines
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: baseLegend(),
          tooltip: baseTooltip()
        },
        scales: {
          x: {
            grid: { display: false },
            ticks: {
              color: PALETTE.text,
              font: { family: FONT_FAMILY, size: 11.5, weight: '600' },
              autoSkip: false,
              maxRotation: 0
            }
          },
          y: {
            position: 'left',
            min: 30,
            max: 60,
            grid: { color: PALETTE.grid },
            ticks: {
              color: PALETTE.softSky,
              font: { family: MONO_FAMILY, size: 10.5 },
              callback: (v) => `${v}%`
            },
            title: {
              display: true,
              text: 'Độ chính xác mAP@50 (%)',
              color: PALETTE.softSky,
              font: { family: FONT_FAMILY, size: 11.5, weight: '700' }
            }
          },
          y1: {
            position: 'right',
            min: 0,
            max: 10000,
            grid: { drawOnChartArea: false },
            ticks: {
              color: PALETTE.muted,
              font: { family: MONO_FAMILY, size: 10.5 }
            },
            title: {
              display: true,
              text: 'Số ảnh huấn luyện',
              color: PALETTE.muted,
              font: { family: FONT_FAMILY, size: 11.5, weight: '700' }
            }
          }
        }
      }
    },
    charts
  );

  // 5. #chartPerClassAP: Grouped bar comparing 4 models' GOLDEN_REAL AP@50 (%) across 6 VN-6 classes
  const apClasses = ['container_trailer', 'bus', 'car', 'truck', 'motorbike', 'bicycle'];
  const apClassLabels = apClasses.map((c) => CLASS_LABELS_VI[c] || c);

  mountCanvas(
    'chartPerClassAP',
    {
      type: 'bar',
      data: {
        labels: apClassLabels,
        datasets: models.map((m) => {
          const col = getModelColor(m.model_key);
          const mapObj = m.per_class_ap50 || {};
          return {
            label: m.display_name,
            data: apClasses.map((c) => toPct(mapObj[c] || 0)),
            backgroundColor: makeVerticalGradient(col, `${col}66`),
            borderColor: col,
            borderWidth: 1,
            borderRadius: 5
          };
        })
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        layout: {
          padding: { left: 4, right: 6 }
        },
        plugins: {
          legend: baseLegend(),
          tooltip: {
            ...baseTooltip(),
            mode: 'index',
            intersect: false,
            callbacks: {
              label: (ctx) => ` ${ctx.dataset.label}: ${ctx.parsed.y.toFixed(1)}% AP@50`
            }
          }
        },
        scales: {
          x: {
            grid: { display: false },
            ticks: {
              color: PALETTE.text,
              font: { family: FONT_FAMILY, size: 11, weight: '600' },
              autoSkip: false,
              maxRotation: 0
            }
          },
          y: {
            min: 0,
            max: 105,
            grid: { color: PALETTE.grid },
            ticks: {
              color: PALETTE.muted,
              font: { family: MONO_FAMILY, size: 10.5 },
              callback: (v) => `${v}%`
            }
          }
        }
      }
    },
    charts
  );

  // 6. #chartWeatherRadar: Interactive Radar comparing 4 models' F1 (%) across 5 weather/density conditions
  const weatherOrder = ['day_clear', 'high_speed', 'night_glare', 'rain_reflection', 'peak_congestion'];
  const weatherLabels = weatherOrder.map((k) => STRATA_LABELS_VI[k] || k);

  mountCanvas(
    'chartWeatherRadar',
    {
      type: 'radar',
      data: {
        labels: weatherLabels,
        datasets: models.map((m) => {
          const col = getModelColor(m.model_key);
          const f1Obj = m.per_stratum_f1 || {};
          return {
            label: m.display_name,
            data: weatherOrder.map((k) => toPct(f1Obj[k] || 0)),
            borderColor: col,
            backgroundColor: `${col}26`,
            borderWidth: 2.5,
            pointBackgroundColor: PALETTE.pointCore,
            pointBorderColor: col,
            pointBorderWidth: 2.2,
            pointRadius: 4.0,
            pointHoverRadius: 6.0
          };
        })
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: baseLegend(),
          tooltip: {
            ...baseTooltip(),
            callbacks: {
              label: (ctx) => ` ${ctx.dataset.label}: ${ctx.parsed.r.toFixed(1)}% F1`
            }
          }
        },
        scales: {
          r: {
            min: 0,
            max: 90,
            angleLines: { color: PALETTE.radarAngle },
            grid: { color: PALETTE.grid },
            pointLabels: {
              color: PALETTE.text,
              font: { family: FONT_FAMILY, size: 11.5, weight: '600' }
            },
            ticks: {
              color: PALETTE.muted,
              backdropColor: 'transparent',
              stepSize: 30,
              font: { family: MONO_FAMILY, size: 9.5 }
            }
          }
        }
      }
    },
    charts
  );

  return {
    charts,
    dispose() {
      for (const key of Object.keys(charts)) {
        if (charts[key]) charts[key].destroy();
      }
    }
  };
}
