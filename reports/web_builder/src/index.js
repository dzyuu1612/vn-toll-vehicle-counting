import { mountTollTwin3D } from './tollTwin.js';
import { mountPareto3D } from './pareto3d.js';
import { mountTwoGateSim } from './twoGateSim.js';
import { mountAnalyticsCharts } from './charts.js';
import { initShowcaseMotion } from './motion.js';
import { mountBentoVisuals } from './bentoVisuals.js';

const VNTraffic3D = {
  mountTollTwin3D,
  mountPareto3D,
  mountTwoGateSim,
  mountAnalyticsCharts,
  initShowcaseMotion,
  mountBentoVisuals,
  version: '1.3.0'
};

if (typeof window !== 'undefined') {
  window.VNTraffic3D = VNTraffic3D;
}

if (typeof globalThis !== 'undefined') {
  globalThis.VNTraffic3D = VNTraffic3D;
}

export {
  mountTollTwin3D,
  mountPareto3D,
  mountTwoGateSim,
  mountAnalyticsCharts,
  initShowcaseMotion,
  mountBentoVisuals
};
export default VNTraffic3D;
