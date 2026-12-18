# report_power gcd
read_liberty "/app/data/NanGate45/lib/NangateOpenCellLibrary_typical.lib"
read_verilog "/app/data/visible/ariane/ariane.v"
set libdir "/app/data/NanGate45/lib/"
set LIB_FILES "
    ${libdir}/NangateOpenCellLibrary_typical.lib \
    ${libdir}/fakeram45_256x16.lib \
    ${libdir}/fakeram45_256x32.lib \
    ${libdir}/fakeram45_256x64.lib \
    ${libdir}/fakeram45_32x32.lib \
    ${libdir}/fakeram45_128x256.lib \
    ${libdir}/fakeram45_128x116.lib \
    ${libdir}/fakeram45_128x32.lib \
    ${libdir}/fakeram45_256x48.lib \
    ${libdir}/fakeram45_512x64.lib \
    ${libdir}/fakeram45_64x62.lib \
    ${libdir}/fakeram45_64x64.lib \
    ${libdir}/fakeram45_64x124.lib \
    "
foreach lib $LIB_FILES {
  read_liberty $lib
}
link_design ariane

read_sdc /app/data/visible/ariane/ariane.sdc
report_power





set_propagated_clock clk_i
read_spef gcd_sky130hd.spef
set_power_activity -input -activity .1
set_power_activity -input_port reset -activity 0
report_power
