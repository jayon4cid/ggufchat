// Free-fly camera for exploring the city. Works with the Input System package
// (Unity 6 default) or the legacy Input Manager.
using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

namespace PortSolana
{
    public class FlyCamera : MonoBehaviour
    {
        public float speed = 60f;
        public float fastMultiplier = 6f;
        public float lookSensitivity = 0.15f;
        public Transform[] viewpoints;

        float yaw, pitch;

        void Start()
        {
            var e = transform.eulerAngles;
            yaw = e.y;
            pitch = e.x > 180f ? e.x - 360f : e.x;
        }

        void Update()
        {
            Vector2 look = Vector2.zero;
            Vector3 move = Vector3.zero;
            bool lookHeld = false, fast = false;
            float scroll = 0f;
            int jump = -1;
#if ENABLE_INPUT_SYSTEM
            var kb = Keyboard.current;
            var mouse = Mouse.current;
            if (kb == null || mouse == null) return;
            lookHeld = mouse.rightButton.isPressed;
            look = mouse.delta.ReadValue();
            scroll = mouse.scroll.ReadValue().y / 120f;
            fast = kb.leftShiftKey.isPressed;
            move.z = (kb.wKey.isPressed ? 1 : 0) - (kb.sKey.isPressed ? 1 : 0);
            move.x = (kb.dKey.isPressed ? 1 : 0) - (kb.aKey.isPressed ? 1 : 0);
            move.y = (kb.eKey.isPressed ? 1 : 0) - (kb.qKey.isPressed ? 1 : 0);
            if (kb.digit1Key.wasPressedThisFrame) jump = 0;
            if (kb.digit2Key.wasPressedThisFrame) jump = 1;
            if (kb.digit3Key.wasPressedThisFrame) jump = 2;
            if (kb.digit4Key.wasPressedThisFrame) jump = 3;
#else
            lookHeld = Input.GetMouseButton(1);
            look = new Vector2(Input.GetAxisRaw("Mouse X"), Input.GetAxisRaw("Mouse Y")) * 10f;
            scroll = Input.mouseScrollDelta.y;
            fast = Input.GetKey(KeyCode.LeftShift);
            move.z = (Input.GetKey(KeyCode.W) ? 1 : 0) - (Input.GetKey(KeyCode.S) ? 1 : 0);
            move.x = (Input.GetKey(KeyCode.D) ? 1 : 0) - (Input.GetKey(KeyCode.A) ? 1 : 0);
            move.y = (Input.GetKey(KeyCode.E) ? 1 : 0) - (Input.GetKey(KeyCode.Q) ? 1 : 0);
            for (int i = 0; i < 4; i++) if (Input.GetKeyDown(KeyCode.Alpha1 + i)) jump = i;
#endif
            if (jump >= 0 && viewpoints != null && jump < viewpoints.Length && viewpoints[jump] != null)
            {
                transform.SetPositionAndRotation(viewpoints[jump].position, viewpoints[jump].rotation);
                Start();
            }
            if (lookHeld)
            {
                yaw += look.x * lookSensitivity;
                pitch = Mathf.Clamp(pitch - look.y * lookSensitivity, -89f, 89f);
                transform.rotation = Quaternion.Euler(pitch, yaw, 0f);
            }
            speed = Mathf.Clamp(speed * (1f + scroll * 0.1f), 2f, 2000f);
            float s = speed * (fast ? fastMultiplier : 1f) * Time.unscaledDeltaTime;
            transform.position += (transform.right * move.x + transform.forward * move.z) * s + Vector3.up * move.y * s;
        }
    }
}
