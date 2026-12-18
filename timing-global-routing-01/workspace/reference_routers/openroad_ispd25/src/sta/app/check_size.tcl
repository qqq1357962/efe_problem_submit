set DEF_FILE /app/data/visible/ariane/ariane.def
set NETLIST_FILE /app/data/visible/ariane/ariane.v.gz
set SDC_FILE /app/data/visible/ariane/ariane.sdc
set DESIGN_NAME ariane

# read_liberty "/app/data/NanGate45/lib/NangateOpenCellLibrary_typical.lib"
read_verilog $NETLIST_FILE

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
#link_design ariane
link_design $DESIGN_NAME

read_sdc $SDC_FILE
report_power