# RK-XCKU5P 32-bit DDR4 MIG (xilinx.com:ip:ddr4 v2.2) deterministic IP generation Tcl.
#
# Appended to the LiteX Vivado `pre_synthesis_commands` by
# `add_rk_xcku5p_mig_ip_tcl()` in `targets/_rk_xcku5p_mig.py`. Replaces a checked-in `.xci`
# with a reproducible board-local IP definition (2x MT40A512M16LY-075, 2 GiB, DDR4-2666).
create_ip -vendor xilinx.com -name ddr4 -module_name rk_xcku5p_ddr4
set obj [get_ips rk_xcku5p_ddr4]
set_property -dict [list \
    CONFIG.C0.DDR4_MemoryPart {MT40A512M16LY-075} \
    CONFIG.C0.DDR4_MemoryType {Components} \
    CONFIG.C0.DDR4_Slot {Single} \
    CONFIG.C0.DDR4_DataWidth {32} \
    CONFIG.C0.DDR4_TimePeriod {750} \
    CONFIG.C0.DDR4_InputClockPeriod {5000} \
    CONFIG.C0.DDR4_PhyClockRatio {4:1} \
    CONFIG.C0.DDR4_AxiSelection {true} \
    CONFIG.C0.DDR4_AxiDataWidth {256} \
    CONFIG.C0.DDR4_AxiAddressWidth {31} \
    CONFIG.C0.DDR4_AxiIDWidth {4} \
    CONFIG.C0.DDR4_AxiNarrowBurst {true} \
    CONFIG.C0.DDR4_DataMask {DM_NO_DBI} \
    CONFIG.C0.DDR4_MemoryVoltage {1.2V} \
    CONFIG.C0.DDR4_Ordering {Normal} \
    CONFIG.System_Clock {No_Buffer} \
    CONFIG.Reference_Clock {Differential} \
] $obj
generate_target all $obj
synth_ip $obj
