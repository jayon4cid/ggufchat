// Slowly scrolls the water texture so the sea and the bay look alive.
// Uses per-renderer material instances so the material asset is never modified.
using UnityEngine;

namespace PortSolana
{
    public class WaterScroll : MonoBehaviour
    {
        public Renderer[] targets;
        public string materialName = "water";
        public Vector2 velocity = new Vector2(0.012f, 0.007f);

        Material[] instances;

        void Start()
        {
            var list = new System.Collections.Generic.List<Material>();
            if (targets == null) return;
            foreach (var r in targets)
            {
                if (r == null) continue;
                var shared = r.sharedMaterials;
                bool hit = false;
                foreach (var m in shared) if (m != null && m.name.StartsWith(materialName)) hit = true;
                if (!hit) continue;
                var mats = r.materials;   // instantiates copies for this renderer
                foreach (var m in mats) if (m.name.StartsWith(materialName)) list.Add(m);
            }
            instances = list.ToArray();
        }

        void Update()
        {
            if (instances == null) return;
            var off = velocity * Time.time;
            foreach (var m in instances) m.mainTextureOffset = off;
        }
    }
}
