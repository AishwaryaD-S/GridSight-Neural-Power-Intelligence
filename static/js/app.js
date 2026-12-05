const darkPlot = {
  paper_bgcolor:"rgba(0,0,0,0)", plot_bgcolor:"rgba(0,0,0,0)",
  font:{family:"IBM Plex Mono, monospace",color:"#91a5b8",size:10},
  xaxis:{gridcolor:"rgba(130,170,190,.10)",zerolinecolor:"rgba(130,170,190,.1)",linecolor:"rgba(130,170,190,.15)"},
  yaxis:{gridcolor:"rgba(130,170,190,.10)",zerolinecolor:"rgba(130,170,190,.1)",linecolor:"rgba(130,170,190,.15)"},
  margin:{t:18,r:20,b:45,l:50},hovermode:"x unified"
};
document.addEventListener("DOMContentLoaded",()=>{
 const input=document.getElementById("dataset"),label=document.getElementById("file-label");
 if(input&&label) input.addEventListener("change",()=>{label.textContent=input.files.length?input.files[0].name.toUpperCase():"NO FILE SELECTED";});
});
