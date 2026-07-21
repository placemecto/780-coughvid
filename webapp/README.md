# Cough classification research results

Static Angular 22 presentation comparing HeAR and Wav2Vec2 embeddings across logistic regression,
RBF-SVM, and Keras MLP cough classifiers. The app
uses standalone components, Angular Router, and accessible SVG ECharts. It does not upload audio,
call a backend, or make clinical predictions.

Requires Node.js 22.22.3 or newer.

From the repository root, the recommended launcher installs the required Node version and npm
dependencies before opening the application:

```bash
bash scripts/start_webapp.sh
```

The commands below are for an environment where Node is already configured.

```bash
npm install
npm start                 # development server
npm test -- --watch=false # unit tests
npm run build             # production build in dist/webapp/
```

Refresh `public/data/results.json` from the repository root with:

```bash
uv run python scripts/export_web_results.py
```
