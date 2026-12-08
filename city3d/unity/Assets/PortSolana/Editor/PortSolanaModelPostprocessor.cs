// Applies city-friendly import settings to the generated FBX and adds colliders.
// Only touches models inside Assets/PortSolana/Models/.
using UnityEditor;
using UnityEngine;

namespace PortSolana.EditorTools
{
    public class PortSolanaModelPostprocessor : AssetPostprocessor
    {
        const string ModelFolder = "/PortSolana/Models/";

        // Chunk prefixes (object names from the generator) that get MeshColliders.
        static readonly string[] SolidPrefixes = { "Terrain_", "Roads_", "Buildings_", "Bridges_", "Landmarks_" };

        bool IsCityModel => assetPath.Replace('\\', '/').Contains(ModelFolder);

        void OnPreprocessModel()
        {
            if (!IsCityModel) return;
            var importer = (ModelImporter)assetImporter;
            // Only on first import, so changes made in the Inspector afterwards are kept.
            if (!importer.importSettingsMissing) return;

            importer.globalScale = 1f;
            importer.useFileScale = true;
            importer.bakeAxisConversion = true;   // Blender Z-up -> Unity Y-up baked into meshes, no root rotation
            importer.importCameras = false;
            importer.importLights = false;
            importer.importAnimation = false;
            importer.animationType = ModelImporterAnimationType.None;
            importer.importBlendShapes = false;
            importer.meshCompression = ModelImporterMeshCompression.Off;
            importer.indexFormat = ModelImporterIndexFormat.Auto;   // 32-bit indices where a chunk needs them
            importer.importNormals = ModelImporterNormals.Import;
            importer.importTangents = ModelImporterTangents.CalculateMikk;
            importer.isReadable = false;
            importer.generateSecondaryUV = false;                    // turn on if you want baked lightmaps (slow)
            importer.materialImportMode = ModelImporterMaterialImportMode.ImportStandard;
        }

        void OnPostprocessModel(GameObject root)
        {
            if (!IsCityModel) return;
            foreach (var mf in root.GetComponentsInChildren<MeshFilter>(true))
            {
                var go = mf.gameObject;
                go.isStatic = true;
                foreach (var prefix in SolidPrefixes)
                {
                    if (!go.name.StartsWith(prefix)) continue;
                    var mc = go.AddComponent<MeshCollider>();
                    mc.sharedMesh = mf.sharedMesh;
                    break;
                }
                // Water: a thin static box at sea level so things can float/land on it.
                if (go.name.StartsWith("Water_"))
                {
                    var r = mf.sharedMesh.bounds;
                    var bc = go.AddComponent<BoxCollider>();
                    bc.center = r.center + new Vector3(0, -0.5f, 0);
                    bc.size = new Vector3(r.size.x, 1f, r.size.z);
                    bc.isTrigger = true;   // a trigger by default: swim/boat logic decides what to do
                }
            }
        }
    }
}
