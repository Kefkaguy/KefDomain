using System;
using System.IO;
using UnityEditor.AssetImporters;
using UnityEngine;
using UnityEngine.Rendering;

// Copy this file into an Assets/Editor folder, then import a .kefscene file.
[ScriptedImporter(1, "kefscene")]
public class KefDomainSnapshotImporter : ScriptedImporter
{
    [Serializable]
    public class Snapshot
    {
        public string format;
        public Part[] objects;
    }

    [Serializable]
    public class Part
    {
        public string id;
        public string name;
        public int revision;
        public float[] xyz;
        public int[] indices;
        public float[] color;
    }

    public override void OnImportAsset(AssetImportContext context)
    {
        Snapshot snapshot = JsonUtility.FromJson<Snapshot>(File.ReadAllText(context.assetPath));
        if (snapshot == null || snapshot.format != "kefdomain.unity-mesh-scene/1" || snapshot.objects == null)
            throw new InvalidDataException("Invalid KefDomain Unity scene");

        foreach (Part part in snapshot.objects)
        {
            if (part == null || string.IsNullOrWhiteSpace(part.id) || part.xyz == null
                || part.xyz.Length < 9 || part.xyz.Length % 3 != 0 || part.indices == null
                || part.indices.Length < 3 || part.indices.Length % 3 != 0)
                throw new InvalidDataException("Invalid KefDomain mesh data");
            foreach (int index in part.indices)
                if (index < 0 || index >= part.xyz.Length / 3)
                    throw new InvalidDataException("Invalid KefDomain triangle index");
        }

        var root = new GameObject(Path.GetFileNameWithoutExtension(context.assetPath));
        context.AddObjectToAsset("root", root);
        context.SetMainObject(root);
        Shader shader = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");
        foreach (Part part in snapshot.objects)
        {
            var vertices = new Vector3[part.xyz.Length / 3];
            for (int i = 0; i < vertices.Length; i++)
                vertices[i] = new Vector3(part.xyz[3 * i], part.xyz[3 * i + 1], part.xyz[3 * i + 2]);
            var mesh = new Mesh { name = part.name, indexFormat = IndexFormat.UInt32 };
            mesh.vertices = vertices;
            mesh.triangles = part.indices;
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            context.AddObjectToAsset("mesh-" + part.id, mesh);

            var instance = new GameObject(part.name);
            instance.transform.SetParent(root.transform, false);
            instance.AddComponent<MeshFilter>().sharedMesh = mesh;
            var renderer = instance.AddComponent<MeshRenderer>();
            if (shader != null && part.color?.Length == 4)
            {
                var material = new Material(shader) { name = part.name };
                material.color = new Color(part.color[0], part.color[1], part.color[2], part.color[3]);
                context.AddObjectToAsset("material-" + part.id, material);
                renderer.sharedMaterial = material;
            }
        }
    }
}
