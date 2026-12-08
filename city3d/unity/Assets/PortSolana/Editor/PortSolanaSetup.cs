// Tools > Port Solana menu: builds materials for the active render pipeline,
// remaps them onto the imported FBX and assembles a ready-to-play demo scene.
using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;

namespace PortSolana.EditorTools
{
    [Serializable] public class MatInfo { public string name; public string texture; public float[] color; public float smoothness; public float metallic; public float emission; }
    [Serializable] public class CityManifest
    {
        public string name;
        public float land_height;
        public float sea_level;
        public MatInfo[] materials;
    }

    public static class PortSolanaSetup
    {
        public const string Root = "Assets/PortSolana";
        const string ModelPath = Root + "/Models/PortSolana.fbx";
        const string MaterialDir = Root + "/Materials";
        const string ScenePath = Root + "/Scenes/PortSolana_Demo.unity";

        enum Pipeline { BuiltIn, URP, HDRP }

        static Pipeline ActivePipeline()
        {
            var rp = QualitySettings.renderPipeline != null ? QualitySettings.renderPipeline : GraphicsSettings.defaultRenderPipeline;
            if (rp == null) return Pipeline.BuiltIn;
            var t = rp.GetType().FullName ?? "";
            if (t.Contains("HighDefinition")) return Pipeline.HDRP;
            return Pipeline.URP;
        }

        public static CityManifest LoadManifest()
        {
            var path = Path.Combine(Root, "city_manifest.json");
            if (!File.Exists(path)) throw new FileNotFoundException("Missing " + path + " - copy the generator output into Assets/PortSolana first.");
            return JsonUtility.FromJson<CityManifest>(File.ReadAllText(path));
        }

        [MenuItem("Tools/Port Solana/Set Up Everything", priority = 0)]
        public static void SetUpEverything()
        {
            CreateMaterials();
            BuildDemoScene();
        }

        [MenuItem("Tools/Port Solana/1 - Create Materials And Remap Model", priority = 11)]
        public static void CreateMaterials()
        {
            var manifest = LoadManifest();
            var pipe = ActivePipeline();
            string shaderName = pipe == Pipeline.URP ? "Universal Render Pipeline/Lit"
                              : pipe == Pipeline.HDRP ? "HDRP/Lit" : "Standard";
            var shader = Shader.Find(shaderName) ?? Shader.Find("Standard");
            if (!AssetDatabase.IsValidFolder(MaterialDir)) AssetDatabase.CreateFolder(Root, "Materials");

            var importer = AssetImporter.GetAtPath(ModelPath) as ModelImporter;
            int count = 0;
            try
            {
                AssetDatabase.StartAssetEditing();
                foreach (var m in manifest.materials)
                {
                    var matPath = $"{MaterialDir}/{m.name}.mat";
                    var mat = AssetDatabase.LoadAssetAtPath<Material>(matPath);
                    if (mat == null)
                    {
                        mat = new Material(shader) { name = m.name };
                        AssetDatabase.CreateAsset(mat, matPath);
                    }
                    else if (mat.shader != shader) mat.shader = shader;
                    Configure(mat, m, pipe);
                    EditorUtility.SetDirty(mat);
                    importer?.AddRemap(new AssetImporter.SourceAssetIdentifier(typeof(Material), m.name), mat);
                    count++;
                }
            }
            finally { AssetDatabase.StopAssetEditing(); }
            AssetDatabase.SaveAssets();
            if (importer != null) importer.SaveAndReimport();
            else Debug.LogWarning($"[PortSolana] {ModelPath} not found; materials were created but not remapped.");
            Debug.Log($"[PortSolana] {count} materials ready ({pipe}, shader '{shader.name}').");
        }

        static void Configure(Material mat, MatInfo m, Pipeline pipe)
        {
            Texture2D tex = string.IsNullOrEmpty(m.texture) ? null
                : AssetDatabase.LoadAssetAtPath<Texture2D>($"{Root}/{m.texture}");
            var col = new Color(m.color[0], m.color[1], m.color[2], 1f);
            // [MainTexture]/[MainColor] map to _MainTex/_BaseMap/_BaseColorMap automatically.
            mat.mainTexture = tex;
            mat.color = tex != null ? Color.white : col;
            string smooth = pipe == Pipeline.BuiltIn ? "_Glossiness" : "_Smoothness";
            if (mat.HasProperty(smooth)) mat.SetFloat(smooth, m.smoothness);
            if (mat.HasProperty("_Metallic")) mat.SetFloat("_Metallic", m.metallic);
            if (m.emission > 0f)
            {
                if (pipe == Pipeline.HDRP && mat.HasProperty("_EmissiveColor"))
                    mat.SetColor("_EmissiveColor", col * m.emission * 100f);
                else if (mat.HasProperty("_EmissionColor"))
                {
                    mat.EnableKeyword("_EMISSION");
                    mat.SetColor("_EmissionColor", col * m.emission);
                    mat.globalIlluminationFlags = MaterialGlobalIlluminationFlags.RealtimeEmissive;
                }
            }
            mat.enableInstancing = true;
        }

        [MenuItem("Tools/Port Solana/2 - Build Demo Scene", priority = 12)]
        public static void BuildDemoScene()
        {
            var manifest = LoadManifest();
            var model = AssetDatabase.LoadAssetAtPath<GameObject>(ModelPath);
            if (model == null) { Debug.LogError($"[PortSolana] {ModelPath} not found."); return; }
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;

            var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
            var city = (GameObject)PrefabUtility.InstantiatePrefab(model, scene);
            city.name = "PortSolana";

            // sun + atmosphere
            var sun = UnityEngine.Object.FindFirstObjectByType<Light>();
            if (sun != null)
            {
                sun.transform.rotation = Quaternion.Euler(48f, -150f, 0f);
                sun.intensity = ActivePipeline() == Pipeline.HDRP ? 100000f : 1.25f;
                sun.color = new Color(1f, 0.96f, 0.9f);
                sun.shadows = LightShadows.Soft;
                RenderSettings.sun = sun;
            }
            RenderSettings.fog = true;
            RenderSettings.fogMode = FogMode.Linear;
            RenderSettings.fogStartDistance = 700f;
            RenderSettings.fogEndDistance = 6500f;
            RenderSettings.fogColor = new Color(0.78f, 0.84f, 0.9f);
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.72f, 0.80f, 0.92f);
            RenderSettings.ambientEquatorColor = new Color(0.68f, 0.70f, 0.70f);
            RenderSettings.ambientGroundColor = new Color(0.35f, 0.38f, 0.33f);
            QualitySettings.shadowDistance = Mathf.Max(QualitySettings.shadowDistance, 600f);

            // Marker empties exported inside the FBX: Markers/Spawn_*, View_*, ViewTarget_*.
            // Reading them from the model means positions are right whatever axis conversion the importer applied.
            var markers = city.transform.Find("Markers");
            var views = new System.Collections.Generic.List<Transform>();
            var vroot = new GameObject("Viewpoints").transform;
            var sroot = new GameObject("SpawnPoints").transform;
            if (markers == null) Debug.LogWarning("[PortSolana] No 'Markers' node in the model; spawn points and viewpoints skipped.");
            else
            {
                foreach (Transform m in markers)
                {
                    if (m.name.StartsWith("Spawn_"))
                    {
                        var t = new GameObject(m.name.Substring(6)).transform;
                        t.SetParent(sroot);
                        t.position = m.position;
                    }
                    else if (m.name.StartsWith("View_"))
                    {
                        var key = m.name.Substring(5);
                        var target = markers.Find("ViewTarget_" + key);
                        var t = new GameObject(key).transform;
                        t.SetParent(vroot);
                        t.position = m.position;
                        if (target != null) t.LookAt(target.position, Vector3.up);
                        if (key == "overview") views.Insert(0, t); else views.Add(t);
                    }
                }
            }

            // camera at the overview viewpoint with a fly controller
            var cam = Camera.main;
            if (cam != null)
            {
                cam.farClipPlane = 9000f;
                cam.nearClipPlane = 0.3f;
                if (views.Count > 0) cam.transform.SetPositionAndRotation(views[0].position, views[0].rotation);
                var fly = cam.gameObject.AddComponent<PortSolana.FlyCamera>();
                fly.viewpoints = views.ToArray();
            }

            // animate the sea
            var water = new GameObject("WaterAnimator").AddComponent<PortSolana.WaterScroll>();
            water.targets = city.GetComponentsInChildren<Renderer>();

            Directory.CreateDirectory(Path.GetDirectoryName(ScenePath));
            EditorSceneManager.SaveScene(scene, ScenePath);
            Debug.Log($"[PortSolana] Demo scene saved to {ScenePath}. Press Play: right mouse = look, WASD/QE = move, Shift = fast, 1-4 = viewpoints.");
        }

    }
}
