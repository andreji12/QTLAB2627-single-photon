import ctypes
from picosdk.ps5000a import ps5000a as ps
from picosdk.functions import assert_pico_ok

handle = ctypes.c_int16()
res = ps.PS5000A_DEVICE_RESOLUTION["PS5000A_DR_8BIT"]
status = ps.ps5000aOpenUnit(ctypes.byref(handle), None, res)

# 282 = alimentatore esterno non collegato, 286 = porta USB non 3.0:
# non sono errori veri, basta confermare la sorgente di alimentazione
if status in (282, 286):
    status = ps.ps5000aChangePowerSource(handle, status)
assert_pico_ok(status)

buf = ctypes.create_string_buffer(64)
req = ctypes.c_int16()
for info, name in [(0, "Driver"), (3, "Modello"), (4, "Seriale")]:
    ps.ps5000aGetUnitInfo(handle, buf, 64, ctypes.byref(req), info)
    print(f"{name}: {buf.value.decode()}")

ps.ps5000aCloseUnit(handle)
print("Chiuso correttamente.")